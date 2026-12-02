# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4"]
# ///
"""Figures of Section 11.5 (guidance, latent diffusion and text-to-image). Writes fig115.json (one SVG string per
figure) and prints the numbers quoted in the text.   cd tools/figures && uv run fig115.py
Then paste with:  uv run fig115.py --paste   (replaces <!--FIG:name--> markers, or an existing figure that
carries data-fig="name", in site/lectures/ch11/05-text-to-image.html).

The toy model is the one of widget c11guide and of the section's Python: three classes in the plane, each a
mixture of round Gaussians; the exact noise prediction of a variance-preserving diffusion (linear beta schedule,
T = 1000) is known in closed form, so guidance can be computed without training a network."""
import json, math, os, re, sys, subprocess
import numpy as np
from svgkit import f, arrow, text, tex

HERE = os.path.dirname(os.path.abspath(__file__))
out, nums = {}, {}

# ---------------------------------------------------------------- the toy model
CL = {0: [(1.0, (-1.6, 1.0), 0.45)],
      1: [(0.5, (1.4, 1.2), 0.45), (0.5, (0.2, -1.3), 0.45)],
      2: [(1.0, (-1.2, -1.6), 0.45)]}
COL = {0: 'p-blue', 1: 'p-orange', 2: 'p-teal'}
betas = np.linspace(1e-4, 0.02, 1000); abar = np.cumprod(1 - betas)

def comps(c):
    if c is None:
        return [(w / 3, np.array(m), s) for k in CL for (w, m, s) in CL[k]]
    return [(w, np.array(m), s) for (w, m, s) in CL[c]]

def score(x, ab, cs):
    L, G = [], []
    for w, m, s in cs:
        v = ab * s * s + 1 - ab; d = x - np.sqrt(ab) * m
        L.append(np.log(w) - (d ** 2).sum(1) / (2 * v) - np.log(v)); G.append(-d / v)
    L = np.array(L); L -= L.max(0); R = np.exp(L); R /= R.sum(0)
    return sum(R[k][:, None] * G[k] for k in range(len(cs)))

def eps(x, t, c, w):
    ab = abar[t]; su = score(x, ab, comps(None)); sc = score(x, ab, comps(c))
    return -np.sqrt(1 - ab) * (su + w * (sc - su))

def ddim(x, c, w, steps=50, t0=999):
    ts = np.unique(np.linspace(0, t0, steps + 1).round().astype(int))[::-1]
    for i, t in enumerate(ts):
        e = eps(x, t, c, w); ab = abar[t]; x0 = (x - np.sqrt(1 - ab) * e) / np.sqrt(ab)
        abp = abar[ts[i + 1]] if i + 1 < len(ts) else 1.0
        x = np.sqrt(abp) * x0 + np.sqrt(1 - abp) * e
    return x

def logp0(x, cs):
    o = [np.log(w) - ((x - m) ** 2).sum(1) / (2 * s * s) - np.log(2 * np.pi * s * s) for w, m, s in cs]
    return np.logaddexp.reduce(np.array(o), 0)

def post(x, c):
    lc = np.array([logp0(x, comps(k)) for k in CL]); return np.exp(lc[c] - np.logaddexp.reduce(lc, 0))

def sample_true(c, n, rng):
    cs = comps(c); ws = np.array([w for w, _, _ in cs]); k = rng.choice(len(cs), n, p=ws / ws.sum())
    return np.array([cs[i][1] for i in k]) + rng.normal(size=(n, 2)) * np.array([cs[i][2] for i in k])[:, None]

def metrics(x, c, thr, sd_true):
    return dict(inclass=float((post(x, c) > .5).mean()), spread=float(np.sqrt(x.var(0).mean()) / sd_true),
                off=float((logp0(x, comps(c)) < thr).mean()), mode2=float((x[:, 1] < 0).mean()))

rng = np.random.default_rng(0)
TGT = 1
tr = sample_true(TGT, 200000, rng)
THR = float(np.quantile(logp0(tr, comps(TGT)), 0.01)); SD = float(np.sqrt(tr.var(0).mean()))
nums['true_inclass'] = float((post(tr[:20000], TGT) > .5).mean())
X0 = np.random.default_rng(1).normal(size=(1000, 2))
WS = [0, 1, 3, 7.5]
SAMP = {}
for w in [0, 1, 2, 3, 5, 7.5, 10]:
    x = ddim(X0.copy(), TGT, w); SAMP[w] = x
    nums[f'w={w}'] = {k: round(v, 3) for k, v in metrics(x, TGT, THR, SD).items()}

def L(lib=[]):
    if not lib:
        js = os.path.join(HERE, '../../site/js/icons-data.js')
        o = subprocess.run(['node', '-e', f"global.window={{}};require({json.dumps(js)});process.stdout.write(JSON.stringify(window.COURSE_ICONS.groups))"],
                           capture_output=True, text=True, check=True).stdout
        lib.append({it[0]: it[2] for _, _, items in json.loads(o) for it in items})
    return lib[0]
def icon(key, x, y, s=30):
    return f'<svg class="licon" x="{f(x)}" y="{f(y)}" width="{s}" height="{s}" viewBox="0 0 24 24" aria-hidden="true">{L()[key]}</svg>'
def box(x, y, w, h, col, extra=''):
    return f'<g class="{col}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="10" style="stroke-width:2{extra}"/></g>'

# ---------------------------------------------------------------- 1. a conditional denoiser
g = ['<svg class="fig big" viewBox="0 0 640 210" role="img" aria-label="A conditional denoiser. Three inputs, the noisy image x_t, the step t and the condition c (for example the text a red fox in the snow), go into one network, which outputs its estimate of the noise in the image.">']
ins = [('p-slate', 'img', 'noisy image', '\\(\\mathbf{x}_t\\)', 22), ('p-gold', 'time', 'step', '\\(t\\)', 82), ('p-blue', 'token', 'condition', '\\(c\\): “a red fox in the snow”', 142)]
for col, ic, name, sym, y in ins:
    g.append(box(10, y, 210, 50, col) + f'<g class="{col}">{icon(ic, 18, y + 10)}{text(56, y + 22, name, "pt h")}</g>' + tex(56, y + 42, sym, 'sm'))
    g.append(f'<g class="{col}">{arrow(222, y + 25, 300, 105, w=2.2)}</g>')
g.append(box(302, 52, 176, 106, 'p-purple') + f'<g class="p-purple">{icon("gen", 374, 62, 32)}{text(390, 120, "denoiser", "pt h", "middle")}</g>' + tex(390, 146, '\\(\\boldsymbol{\\epsilon}_\\theta(\\mathbf{x}_t, t, c)\\)', 'sm', 'middle'))
g.append(f'<g class="p-rose">{arrow(480, 105, 512, 105, w=2.4)}</g>' + box(514, 72, 118, 66, 'p-rose') + f'<g class="p-rose">{text(573, 100, "noise", "pt h", "middle")}{text(573, 120, "estimate", "pt h", "middle")}</g>')
g.append(text(320, 204, 'the same denoiser as in Section 11.4, with one more input', 'sm', 'middle'))
g.append('</svg>'); out['condnet'] = ''.join(g)

# ---------------------------------------------------------------- 2. guidance as vector arithmetic
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Two vector diagrams. Left, classifier guidance: the score of the image distribution plus w times the gradient of a classifier gives the guided direction. Right, classifier-free guidance: the unconditional and conditional noise predictions are two arrows from the same point; the guided prediction lies on the line through their tips, w times as far from the unconditional tip, so w = 0 is unconditional, w = 1 conditional and w = 3 goes beyond.">']
for k, (ox, title, col) in enumerate([(8, 'classifier guidance', 'p-orange'), (330, 'classifier-free guidance', 'p-purple')]):
    g.append(f'<rect x="{ox}" y="32" width="302" height="200" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<g class="{col}">{text(ox + 151, 22, title, "pt h", "middle")}</g>')
P = (58, 196)
g.append(f'<g class="p-slate"><circle class="pd" cx="{P[0]}" cy="{P[1]}" r="5"/></g>' + text(P[0] - 8, P[1] + 20, 'x', 'sm'))
A1 = (168, 150); A2 = (230, 66)
g.append(f'<g class="p-blue">{arrow(*P, *A1, w=2.6)}</g>' + tex(122, 196, '\\(\\nabla \\log p_t(\\mathbf{x})\\)', 'sm pt', 'start'))
g.append(f'<g class="p-orange">{arrow(*A1, *A2, w=2.6)}</g>' + f'<g class="p-orange">{tex(206, 128, "\\(w\\,\\nabla \\log p(c\\mid\\mathbf{x})\\)", "sm pt", "start")}</g>')
g.append(f'<g class="p-purple">{arrow(*P, *A2, w=3)}</g>' + f'<g class="p-purple">{text(96, 104, "guided", "pt h")}</g>')
O = (372, 206); EU = (496, 186); EC = (474, 154)
def along(w): return (EU[0] + w * (EC[0] - EU[0]), EU[1] + w * (EC[1] - EU[1]))
g.append(f'<g class="p-slate"><line class="ps" x1="{EU[0]}" y1="{EU[1]}" x2="{f(along(3.4)[0])}" y2="{f(along(3.4)[1])}" style="stroke-dasharray:5 5;stroke-width:1.6"/></g>')
g.append(f'<g class="p-slate">{arrow(*O, *EU, w=2.6)}</g>')
g.append(f'<g class="p-blue">{arrow(*O, *EC, w=2.6)}</g>')
g.append(tex(352, 62, '\\(\\tilde{\\boldsymbol\\epsilon} = \\boldsymbol\\epsilon(\\mathbf{x}_t,\\varnothing) + w\\,[\\boldsymbol\\epsilon(\\mathbf{x}_t,c) - \\boldsymbol\\epsilon(\\mathbf{x}_t,\\varnothing)]\\)', 'sm', 'start'))
G3 = along(3)
g.append(f'<g class="p-purple">{arrow(*O, *G3, w=3)}</g>')
for w, lab, col in ((0, 'w = 0: no prompt', 'p-slate'), (1, 'w = 1: with prompt', 'p-blue'), (3, 'w = 3: guided', 'p-purple')):
    x, y = along(w)
    g.append(f'<g class="{col}"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="4.5"/>{text(x + 12, y + 5, lab, "pt sm")}</g>')
g.append(text(160, 246, 'needs a separate classifier of noisy images', 'sm', 'middle') + text(481, 246, 'one network, run twice: with and without c', 'sm', 'middle'))
g.append('</svg>'); out['guidevec'] = ''.join(g)

# ---------------------------------------------------------------- 3. samples at four guidance scales
g = ['<svg class="fig big xl" viewBox="0 0 640 290" role="img" aria-label="Samples from the toy model for the orange class at four guidance scales. w = 0: samples spread over all three classes. w = 1: they match the orange class, both of its blobs. w = 3: tighter, the lower orange blob is thinning out. w = 7.5: a small tight cluster at the far edge of the upper orange blob, partly outside the data.">']
PW = 152
def tx_(ox): return lambda x: ox + PW / 2 + (x - 0.3) * 24.5
ty_ = lambda y: 132 - (y + 0.2) * 24.5
for i, w in enumerate(WS):
    ox = 6 + i * (PW + 6); tx = tx_(ox)
    g.append(f'<rect x="{ox}" y="40" width="{PW}" height="184" rx="9" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<clipPath id="c11s5clip{i}"><rect x="{ox}" y="40" width="{PW}" height="184" rx="9"/></clipPath><g clip-path="url(#c11s5clip{i})">')
    for c in CL:
        for _, m, s in comps(c):
            g.append(f'<g class="{COL[c]}"><circle class="ps" cx="{f(tx(m[0]))}" cy="{f(ty_(m[1]))}" r="{f(2 * s * 24.5)}" style="fill:var(--ps);fill-opacity:.14;stroke-width:1.2;stroke-dasharray:3 3"/></g>')
    x = SAMP[w][:260]
    lab = np.argmax(np.array([logp0(x, comps(k)) for k in CL]), 0)
    for c in CL:
        pts = x[lab == c]
        g.append(f'<g class="{COL[c]}">' + ''.join(f'<circle class="pd" cx="{f(tx(a))}" cy="{f(ty_(b))}" r="2.1"/>' for a, b in pts) + '</g>')
    g.append('</g>')
    g.append(f'<g class="p-purple">{text(ox + PW / 2, 28, f"w = {w}", "pt h", "middle")}</g>')
    m = nums[f'w={w}']
    g.append(text(ox + PW / 2, 244, f'orange: {round(m["inclass"] * 100)} %', 'sm', 'middle'))
    g.append(text(ox + PW / 2, 262, f'spread: {m["spread"]:.2f}', 'sm', 'middle'))
    g.append(text(ox + PW / 2, 280, f'outside orange: {round(m["off"] * 100)} %', 'sm', 'middle'))
g.append('</svg>'); out['cfgpanels'] = ''.join(g)

# ---------------------------------------------------------------- 4. pixels vs latents
npx, nlat = 512 * 512 * 3, 64 * 64 * 4
nums['pixels'] = npx; nums['latents'] = nlat; nums['ratio'] = npx / nlat
nums['positions'] = (512 * 512, 64 * 64, 512 * 512 / (64 * 64))
s1 = 170; s2 = s1 / math.sqrt(npx / nlat)
g = ['<svg class="fig big" viewBox="0 0 640 240" role="img" aria-label="Area drawn to scale: a 512 by 512 image with 3 color channels is 786,432 numbers; its latent, 64 by 64 with 4 channels, is 16,384 numbers, 48 times fewer.">']
for k in range(3):
    g.append(f'<g class="p-rose"><rect class="pf" x="{f(40 + 8 * (2 - k))}" y="{f(12 + 8 * k)}" width="{f(s1)}" height="{f(s1)}" rx="4" style="stroke-width:1.6"/></g>')
g.append(f'<g class="p-rose">{text(141, 228, "image 512 × 512 × 3", "pt h", "middle")}</g>')
g.append(text(141, 104, '786,432', 'h', 'middle') + text(141, 124, 'numbers', 'sm', 'middle'))
g.append(f'<g class="p-purple">{arrow(262, 115, 352, 115, w=2.6)}{text(307, 102, "encoder", "pt sm", "middle")}</g>')
for k in range(4):
    g.append(f'<g class="p-green"><rect class="pf" x="{f(380 + 4 * (3 - k))}" y="{f(96 + 4 * k)}" width="{f(s2)}" height="{f(s2)}" rx="2" style="stroke-width:1.4"/></g>')
g.append(f'<g class="p-green">{text(398, 162, "latent 64 × 64 × 4", "pt h", "middle")}</g>' + text(398, 182, '16,384 numbers', 'sm', 'middle'))
g.append(f'<g class="p-purple">{text(540, 104, "48×", "pt h", "middle")}</g>' + text(540, 124, 'fewer numbers', 'sm', 'middle') + text(540, 142, '(areas to scale)', 'sm', 'middle'))
g.append('</svg>'); out['sizes'] = ''.join(g)

# ---------------------------------------------------------------- 5. latent diffusion architecture (after Rombach et al. 2022, Fig. 3)
g = ['<svg class="fig big xl" viewBox="0 0 640 310" role="img" aria-label="The latent diffusion architecture. In pixel space an encoder E turns the image x into a latent z and a decoder D turns a latent back into an image. In latent space the diffusion process adds noise to z until z_T; a denoising U-Net, run T times, removes it again. Its cross-attention layers take queries from the latent and keys and values from the conditioning: a text, a semantic map or an image, each turned into tokens by an encoder tau.">']
g.append(box(6, 30, 120, 270, 'p-rose', ';fill-opacity:.35') + f'<g class="p-rose">{text(66, 22, "pixel space", "pt h", "middle")}</g>')
g.append(box(138, 30, 362, 270, 'p-green', ';fill-opacity:.35') + f'<g class="p-green">{text(319, 22, "latent space", "pt h", "middle")}</g>')
g.append(box(512, 30, 122, 270, 'p-slate', ';fill-opacity:.35') + f'<g class="p-slate">{text(573, 22, "conditioning", "pt h", "middle")}</g>')
# pixel space: x -> E ; D -> x~
g.append(f'<g class="p-rose"><rect class="pd" x="40" y="52" width="52" height="40" rx="5" style="opacity:.85"/></g>' + tex(66, 108, '\\(\\mathbf{x}\\)', 'h', 'middle'))
g.append(f'<g class="p-rose"><rect class="pd" x="40" y="228" width="52" height="40" rx="5" style="opacity:.85"/></g>' + tex(66, 288, '\\(\\tilde{\\mathbf{x}}\\)', 'h', 'middle'))
g.append(f'<g class="p-purple"><path class="pf" d="M100,60 L140,68 L140,84 L100,92 z" style="stroke-width:1.6"/>{text(150, 54, "E", "pt h")}</g>')
g.append(f'<g class="p-purple"><path class="pf" d="M140,236 L100,244 L100,260 L140,268 z" style="stroke-width:1.6"/>{text(150, 284, "D", "pt h")}</g>')
# latent: z -> diffusion -> z_T ; U-Net ; z_T-1 ... -> z
g.append(f'<g class="p-green"><rect class="pd" x="160" y="62" width="30" height="30" rx="3"/></g>' + tex(175, 110, '\\(\\mathbf{z}\\)', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(194, 77, 432, 77, w=2.2)}{text(312, 66, "diffusion process: add noise", "pt sm", "middle")}</g>')
g.append(f'<g class="p-slate"><rect class="pf" x="440" y="62" width="30" height="30" rx="3" style="stroke-dasharray:3 2"/></g>' + tex(455, 110, '\\(\\mathbf{z}_T\\)', 'sm', 'middle'))
# U-Net: down blocks, bottleneck, up blocks
UX = [(206, 58), (238, 44), (270, 30), (302, 44), (334, 58)]
for i, (x, h) in enumerate(UX):
    g.append(f'<g class="p-blue"><rect class="pf" x="{x}" y="{f(196 - h / 2)}" width="24" height="{h}" rx="3" style="stroke-width:1.5"/></g>')
for i in range(len(UX) - 1):
    g.append(f'<g class="p-blue"><line class="ps" x1="{UX[i][0] + 24}" y1="196" x2="{UX[i + 1][0]}" y2="196" style="stroke-width:1.5"/></g>')
g.append(f'<g class="p-slate"><path class="ps" d="M218,{196 - 29} C218,140 346,140 346,{196 - 29}" style="fill:none;stroke-width:1.3;stroke-dasharray:4 3"/><path class="ps" d="M250,{196 - 22} C250,156 314,156 314,{196 - 22}" style="fill:none;stroke-width:1.3;stroke-dasharray:4 3"/></g>')
for x, h in UX[1:4]:
    g.append(f'<g class="p-gold"><rect class="pd" x="{x + 4}" y="{f(196 + h / 2 + 4)}" width="16" height="14" rx="2"/></g>' + text(x + 12, 196 + h / 2 + 15, 'QKV', 'sm', 'middle', ' style="font-size:8px;font-weight:700;fill:var(--surface)"'))
g.append(f'<g class="p-blue">{text(282, 134, "denoising U-Net", "pt h", "middle")}</g>' + tex(282, 248, '\\(\\boldsymbol{\\epsilon}_\\theta\\), run \\(T\\) times', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(455, 96, 455, 180, w=2)}{arrow(440, 196, 362, 196, w=2.2)}</g>' + tex(470, 186, '\\(\\mathbf{z}_{t}\\)', 'sm', 'start'))
g.append(f'<g class="p-slate">{arrow(204, 196, 178, 196, w=2.2)}</g>' + f'<g class="p-green"><rect class="pd" x="148" y="238" width="28" height="28" rx="3"/></g>')
g.append(f'<g class="p-slate"><line class="ps" x1="190" y1="196" x2="190" y2="226" style="stroke-width:2"/>{arrow(190, 226, 178, 246, w=2)}</g>' + tex(196, 222, '\\(\\mathbf{z}_{t-1}\\)', 'sm', 'start'))
g.append(f'<g class="p-slate"><path class="ps" d="M455,212 L455,280 L200,280" style="fill:none;stroke-width:1.4;stroke-dasharray:5 4"/></g>' + text(330, 296, 'repeat from noise to a clean latent', 'sm', 'middle'))
# conditioning
for i, (lab, ic) in enumerate([('text', 'token'), ('layout', 'map'), ('image', 'img')]):
    y = 52 + i * 52
    g.append(box(522, y, 102, 40, 'p-slate') + f'<g class="p-slate">{icon(ic, 528, y + 8, 24)}{text(558, y + 25, lab, "pt sm")}</g>')
g.append(f'<g class="p-gold"><path class="pf" d="M546,214 L600,214 L590,240 L556,240 z" style="stroke-width:1.6"/>{text(573, 260, "encoder τ", "pt h", "middle")}</g>')
g.append(f'<g class="p-slate"><line class="ps" x1="573" y1="200" x2="573" y2="212" style="stroke-width:2"/></g>')
g.append(f'<g class="p-gold">{arrow(546, 228, 326, 228, w=2.2)}{text(508, 246, "keys, values", "pt sm", "middle")}</g>')
g.append('</svg>'); out['ldm'] = ''.join(g)

# ---------------------------------------------------------------- 6. CLIP: a similarity matrix
CAP = ['a dog on the grass', 'a red sports car', 'a bowl of hot soup', 'a lake below mountains']
r = np.random.default_rng(4)
T = r.normal(size=(4, 8)); I = T + 0.55 * r.normal(size=(4, 8))
T /= np.linalg.norm(T, axis=1, keepdims=True); I /= np.linalg.norm(I, axis=1, keepdims=True)
S = T @ I.T; nums['clip_diag'] = np.diag(S).round(2).tolist(); nums['clip_offmax'] = float((S - 9 * np.eye(4)).max().round(2))
PIC = {0: '<circle cx="12" cy="11" r="6"/><path d="M6 8 L4 4 L9 6 M18 8 L20 4 L15 6"/><circle class="i-f" cx="10" cy="10" r="1"/><circle class="i-f" cx="14" cy="10" r="1"/><path d="M3 21h18"/>',
       1: '<path d="M3 15l2-5h11l4 5v3H3z"/><circle class="i-f" cx="7.5" cy="18" r="2"/><circle class="i-f" cx="16.5" cy="18" r="2"/>',
       2: '<path d="M3 12h18a9 7 0 0 1-18 0z"/><path d="M9 4c-1 2 1 3 0 5M14 4c-1 2 1 3 0 5"/>',
       3: '<path d="M2 16l6-9 4 6 3-4 7 7z"/><path class="i-s" d="M2 19h20"/>'}
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Contrastive language-image pre-training. Four captions and four images give a 4 by 4 table of similarities between the text and image embeddings. Training makes the matching pairs on the diagonal large and every other entry small.">']
CX, CY, CW = 246, 58, 70
cols = ['p-orange', 'p-rose', 'p-gold', 'p-teal']
for j in range(4):
    g.append(f'<g class="{cols[j]}"><rect class="pf" x="{CX + j * CW + 14}" y="6" width="42" height="42" rx="7" style="stroke-width:1.5"/><svg class="licon" x="{CX + j * CW + 20}" y="12" width="30" height="30" viewBox="0 0 24 24" aria-hidden="true">{PIC[j]}</svg></g>')
for i in range(4):
    g.append(text(CX - 10, CY + i * 46 + 28, CAP[i], 'sm', 'end'))
    for j in range(4):
        v = S[i, j]; col = 'p-green' if i == j else 'p-slate'
        op = .25 + .65 * max(0, v) if i == j else .12 + .4 * max(0, v)
        g.append(f'<g class="{col}"><rect class="pd" x="{CX + j * CW + 3}" y="{CY + i * 46 + 3}" width="{CW - 6}" height="40" rx="6" style="opacity:{op:.2f}"/></g>')
        g.append(text(CX + j * CW + CW / 2, CY + i * 46 + 28, f'{v:.2f}'.replace('-', '−'), 'h' if i == j else 'sm', 'middle'))
g.append(f'<g class="p-blue">{text(120, 30, "text encoder", "pt h", "middle")}</g>' + f'<g class="p-orange">{text(522, 32, "image encoder", "pt h", "start")}</g>')
g.append(text(560, 120, 'push the', 'sm', 'middle') + f'<g class="p-green">{text(560, 138, "diagonal up", "pt h", "middle")}</g>' + text(560, 158, 'and the rest down', 'sm', 'middle'))
g.append(text(386, 256, 'cosine similarity of the two embeddings', 'sm', 'middle'))
g.append('</svg>'); out['clip'] = ''.join(g)

# ---------------------------------------------------------------- 7. cross-attention maps
G = 8; yy, xx = np.mgrid[0:G, 0:G] + 0.5
sun = np.exp(-((xx - 5.6) ** 2 + (yy - 2.2) ** 2) / 1.3)
hill = 1 / (1 + np.exp(-(yy - (5.2 + 0.9 * np.sin(xx / 1.6))) * 3))
sky = 1 - hill
F = np.stack([sky, sun, hill], -1)                       # each latent cell: how much sky, sun, hill
TOK = ['a', 'red', 'sun', 'over', 'blue', 'hills']
K = np.array([[.3, .3, .3], [0, 3.2, .2], [0, 4, 0], [.3, .3, .3], [.8, 0, 3], [0, 0, 4]])
A = np.exp(F @ K.T); A /= A.sum(-1, keepdims=True)       # softmax over the six tokens, per cell
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Cross-attention. Each position of the latent image (an 8 by 8 grid) asks which words of the prompt a red sun over blue hills are relevant to it. The attention to the word sun is strong only near the sun; the attention to hills is strong along the bottom.">']
def grid(ox, oy, M, col, cell=20, op_lo=.06):
    r_ = []
    for i in range(G):
        for j in range(G):
            r_.append(f'<rect class="pd" x="{ox + j * cell}" y="{oy + i * cell}" width="{cell - 1}" height="{cell - 1}" style="opacity:{op_lo + (1 - op_lo) * M[i, j]:.2f}"/>')
    return f'<g class="{col}">' + ''.join(r_) + '</g>'
img = np.zeros((G, G))
g.append(grid(14, 50, sky * .55, 'p-blue') + grid(14, 50, hill * .9, 'p-green', op_lo=0) + grid(14, 50, np.clip(sun * 1.2, 0, 1), 'p-rose', op_lo=0))
g.append(text(94, 36, 'latent positions (queries)', 'sm', 'middle'))
for i, t_ in enumerate(TOK):
    col = 'p-gold' if t_ in ('sun', 'hills') else 'p-slate'
    g.append(f'<g class="{col}"><rect class="pf" x="206" y="{44 + i * 28}" width="72" height="24" rx="12" style="stroke-width:1.4"/>{text(242, 61 + i * 28, t_, "pt sm", "middle")}</g>')
g.append(text(242, 36, 'prompt tokens (keys)', 'sm', 'middle'))
for k, (t_, col, ox) in enumerate([('sun', 'p-rose', 310), ('hills', 'p-green', 476)]):
    M = A[..., TOK.index(t_)]; M = M / M.max()
    g.append(grid(ox, 50, M, col))
    g.append(f'<g class="{col}">{text(ox + 80, 36, "attention to “" + t_ + "”", "pt h", "middle")}</g>')
g.append(f'<g class="p-gold">{arrow(282, 114, 304, 114, w=2)}</g>')
g.append(text(320, 222, 'darker = this position takes more of its update from that word', 'sm', 'middle'))
g.append('</svg>'); out['xattn'] = ''.join(g)
nums['attn_sun_peak'] = float(A[..., 2].max().round(3)); nums['attn_sun_ground'] = float(A[7, 0, 2].round(3))

# ---------------------------------------------------------------- 8. diffusion transformer: patches to tokens
p = 2; ntok = (64 // p) ** 2; npx_tok = (512 // p) ** 2
nums['dit_tokens'] = ntok; nums['pixel_tokens'] = npx_tok; nums['attn_ratio'] = (npx_tok / ntok) ** 2
g = ['<svg class="fig big" viewBox="0 0 640 200" role="img" aria-label="A diffusion transformer. The 64 by 64 by 4 latent is cut into 2 by 2 patches, giving 1,024 tokens. Together with tokens for the step and the prompt they pass through a stack of transformer blocks, and the output tokens are put back together into the predicted noise.">']
for i in range(8):
    for j in range(8):
        g.append(f'<g class="p-green"><rect class="pf" x="{14 + j * 13}" y="{44 + i * 13}" width="12" height="12" style="stroke-width:.6;fill-opacity:{.25 + .5 * ((i // 2 + j // 2) % 2):.2f}"/></g>')
g.append(text(66, 32, 'latent 64 × 64 × 4', 'sm', 'middle') + text(66, 168, 'cut into 2 × 2 patches', 'sm', 'middle'))
g.append(f'<g class="p-slate">{arrow(124, 96, 150, 96, w=2)}</g>')
for k in range(9):
    g.append(f'<g class="p-green"><rect class="pf" x="{156 + k * 16}" y="84" width="13" height="24" rx="3" style="stroke-width:1.2"/></g>')
g.append(text(226, 70, '1,024 image tokens', 'sm', 'middle'))
for k, (col, lab) in enumerate([('p-gold', 't'), ('p-blue', 'text')]):
    g.append(f'<g class="{col}"><rect class="pf" x="{170 + k * 58}" y="128" width="46" height="24" rx="12" style="stroke-width:1.2"/>{text(193 + k * 58, 145, lab, "pt sm", "middle")}</g>')
g.append(f'<g class="p-slate">{arrow(304, 96, 332, 96, w=2)}</g>')
for k in range(4):
    g.append(box(338 + k * 8, 40 + k * 6, 130, 96, 'p-purple', ';fill-opacity:.5'))
g.append(f'<g class="p-purple">{icon("tf", 388, 72, 34)}{text(426, 176, "transformer blocks", "pt h", "middle")}</g>')
g.append(f'<g class="p-slate">{arrow(500, 96, 528, 96, w=2)}</g>' + f'<g class="p-rose"><rect class="pf" x="534" y="56" width="90" height="80" rx="6" style="stroke-width:1.6"/>{text(579, 92, "predicted", "pt sm", "middle")}{text(579, 110, "noise", "pt sm", "middle")}</g>')
g.append('</svg>'); out['dit'] = ''.join(g)

# ---------------------------------------------------------------- 9. flow matching: curved and straightened paths
CS = comps(None)
def vel(x, t):
    a, b = 1 - t, t; Ls, V = [], []
    for w, m, s in CS:
        var = a * a * s * s + b * b; d = x - a * m
        Ls.append(np.log(w) - (d ** 2).sum(1) / (2 * var) - np.log(var))
        V.append(b / var * d - (m + a * s * s / var * d))
    Ls = np.array(Ls); Ls -= Ls.max(0); R = np.exp(Ls); R /= R.sum(0)
    return sum(R[k][:, None] * V[k] for k in range(len(CS)))
def integrate(x, n):
    ts = np.linspace(1, 0, n + 1); path = [x.copy()]
    for i in range(n):
        x = x - (ts[i] - ts[i + 1]) * vel(x, ts[i]); path.append(x.copy())
    return x, np.array(path)
Z = np.random.default_rng(5).normal(size=(2000, 2))
REF, _ = integrate(Z, 400)
for n in (1, 4, 16):
    xn, _ = integrate(Z, n); nums[f'flow_err_{n}'] = float(np.linalg.norm(xn - REF, axis=1).mean().round(2))
data_mean = sample_true(None, 200000, np.random.default_rng(6)).mean(0)
nums['data_mean'] = data_mean.round(2).tolist()
Zs = np.random.default_rng(12).normal(size=(16, 2)) * 1.05
_, PATH = integrate(Zs, 200)
x1, _ = integrate(Zs, 1)
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Two panels with the same 16 starting noise points and the same end points on the data. Left, the learned flow of flow matching: the paths curve, and one big step from the noise lands every sample on the average of the data, between the blobs. Right, after straightening (rectified flow): the paths are straight lines, so one step lands exactly at the end.">']
def tx2(ox): return lambda x: ox + 151 + x * 38
ty2 = lambda y: 132 - y * 38
for k, (ox, title, col) in enumerate([(8, 'flow matching: curved paths', 'p-blue'), (330, 'rectified flow: straight paths', 'p-purple')]):
    tx = tx2(ox)
    g.append(f'<rect x="{ox}" y="34" width="302" height="196" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    g.append(f'<clipPath id="c11s5fclip{k}"><rect x="{ox}" y="34" width="302" height="196" rx="10"/></clipPath><g clip-path="url(#c11s5fclip{k})">')
    g.append(f'<g class="{col}">{text(ox + 151, 24, title, "pt h", "middle")}</g>')
    for c in CL:
        for _, m, s in comps(c):
            g.append(f'<g class="p-green"><circle class="ps" cx="{f(tx(m[0]))}" cy="{f(ty2(m[1]))}" r="{f(2 * s * 38)}" style="fill:var(--ps);fill-opacity:.16;stroke-width:1.2"/></g>')
    for i in range(len(Zs)):
        if k == 0:
            pts = PATH[::5, i]
            d = 'M' + ' L'.join(f'{f(tx(a))},{f(ty2(b))}' for a, b in pts)
        else:
            d = f'M{f(tx(PATH[0, i, 0]))},{f(ty2(PATH[0, i, 1]))} L{f(tx(PATH[-1, i, 0]))},{f(ty2(PATH[-1, i, 1]))}'
        g.append(f'<g class="{col}"><path class="ps" d="{d}" style="fill:none;stroke-width:1.5;opacity:.8"/></g>')
        g.append(f'<g class="p-slate"><circle class="pd" cx="{f(tx(PATH[0, i, 0]))}" cy="{f(ty2(PATH[0, i, 1]))}" r="2.6"/></g>')
        g.append(f'<g class="{col}"><circle class="pd" cx="{f(tx(PATH[-1, i, 0]))}" cy="{f(ty2(PATH[-1, i, 1]))}" r="3.2"/></g>')
    if k == 0:
        mx, my = tx(x1[0, 0]), ty2(x1[0, 1])
        g.append(f'<g class="p-rose"><path class="ps" d="M{f(mx - 6)},{f(my - 6)} L{f(mx + 6)},{f(my + 6)} M{f(mx - 6)},{f(my + 6)} L{f(mx + 6)},{f(my - 6)}" style="stroke-width:3"/></g>')
    g.append('</g>')
g.append(f'<g class="p-rose">{text(160, 250, f"one step lands every sample on ✕ (mean error {nums["flow_err_1"]:.2f})", "pt sm", "middle")}</g>')
g.append(f'<g class="p-purple">{text(481, 250, "one step lands on the end point", "pt sm", "middle")}</g>')
g.append('</svg>'); out['flowpaths'] = ''.join(g)

json.dump(out, open(os.path.join(HERE, 'fig115.json'), 'w'))
print(json.dumps(nums, indent=1))

if '--paste' in sys.argv:
    p = os.path.join(HERE, '../../site/lectures/ch11/05-text-to-image.html')
    s = open(p).read()
    for k, v in out.items():
        v = v.replace('<svg ', f'<svg data-fig="{k}" ', 1)
        s2 = s.replace(f'<!--FIG:{k}-->', v)
        if s2 == s:
            s2 = re.sub(r'<svg data-fig="%s" .*?</svg>' % k, lambda m: v, s, flags=re.S)
        s = s2
    open(p, 'w').write(s)
    print('pasted into', p)
