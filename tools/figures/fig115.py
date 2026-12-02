"""Section 11.5 (the transformer block): every number used in the section, its figures and its widgets.
   Writes fig115.json and pastes the figures into site/lectures/ch11/05-transformer-block.html:
     ffnex    the worked example: one token through a tiny feed-forward network (d = 2, d_ff = 4) and its residual
     ln       the worked example: layer norm and RMSNorm of the token (2, 4, 6, 8); scale and shift invariance
     acts     ReLU, GELU and Swish at a few points; where GELU and Swish dip lowest (figure "acts")
     swiglu   the hidden size of a SwiGLU network that keeps 8 d^2 weights; LLaMA's 11,008
     params   exact parameter counts: GPT-2 small, BERT-base, GPT-3 175B and LLaMA 7B, piece by piece
     depth    the depth experiment (same code as the Python cell c11-s05-depth): 24 feed-forward sublayers on
              32 random tokens, d = 64, with residuals only, post-norm and pre-norm; size of the stream and
              weight gradients per block
     svg      the figures (two, ffn, mem, acts, glu, stream, prepost, count), pasted into their units
       cd tools/figures && uv run --with numpy python fig115.py"""
import json
import math
import numpy as np

r = lambda a, n=3: np.round(np.asarray(a, dtype=float), n).tolist()
out = {}

# ---------------------------------------------------------------- worked example: a tiny feed-forward network
x = np.array([1.0, 2.0])
W1 = np.array([[1.0, -1.0, 0.0, 2.0],
               [1.0, 1.0, -1.0, 0.0]])          # d x d_ff = 2 x 4 (row-vector convention: x W1)
b1 = np.zeros(4)
W2 = np.array([[0.5, 0.0],
               [0.0, 1.0],
               [1.0, 1.0],
               [-0.5, 0.5]])                     # d_ff x d = 4 x 2
b2 = np.zeros(2)
h = x @ W1 + b1
a = np.maximum(h, 0)
f = a @ W2 + b2
out["ffnex"] = {"x": r(x), "W1": r(W1), "W2": r(W2), "h": r(h), "a": r(a), "f": r(f), "y": r(x + f),
                "weights": int(W1.size + W2.size), "biases": int(b1.size + b2.size)}
# a second token through the same network (position-wise: same weights, no mixing)
x2 = np.array([-1.0, 1.0])
h2 = x2 @ W1; a2 = np.maximum(h2, 0); f2 = a2 @ W2
out["ffnex"]["x2"] = r(x2); out["ffnex"]["h2"] = r(h2); out["ffnex"]["a2"] = r(a2); out["ffnex"]["f2"] = r(f2)
X = np.stack([x, x2])
assert np.allclose(np.maximum(X @ W1, 0) @ W2, np.stack([f, f2]))   # the matrix form gives each row on its own

# ---------------------------------------------------------------- worked example: layer norm and RMSNorm
z = np.array([2.0, 4.0, 6.0, 8.0])
mu = z.mean(); var = ((z - mu) ** 2).mean(); sd = math.sqrt(var)
zhat = (z - mu) / sd
rms = math.sqrt((z ** 2).mean())
zr = z / rms
def LN(v): return (v - v.mean()) / v.std()
def RMS(v): return v / np.sqrt((v ** 2).mean())
out["ln"] = {"x": r(z), "mu": float(mu), "var": float(var), "sd": round(sd, 3), "xhat": r(zhat),
             "xhat_mean": round(float(zhat.mean()), 6), "xhat_var": round(float((zhat ** 2).mean()), 6),
             "rms": round(rms, 3), "ms": float((z ** 2).mean()), "xr": r(zr),
             "ln_scale3_same": bool(np.allclose(LN(3 * z), zhat)), "ln_shift5_same": bool(np.allclose(LN(z + 5), zhat)),
             "rms_scale3_same": bool(np.allclose(RMS(3 * z), zr)), "rms_shift5": r(RMS(z + 5)),
             "gamma_beta_example": r(zhat * 2 + 1)}

# ---------------------------------------------------------------- activations
Phi = lambda t: 0.5 * (1 + math.erf(t / math.sqrt(2)))
gelu = lambda t: t * Phi(t)
swish = lambda t: t / (1 + math.exp(-t))
zz = np.linspace(-4, 3, 7001)
g_v = np.array([gelu(t) for t in zz]); s_v = np.array([swish(t) for t in zz])
out["acts"] = {"gelu": {str(t): round(gelu(t), 3) for t in (-2, -1, 0, 1, 2)},
               "swish": {str(t): round(swish(t), 3) for t in (-2, -1, 0, 1, 2)},
               "gelu_min": [round(float(zz[g_v.argmin()]), 2), round(float(g_v.min()), 3)],
               "swish_min": [round(float(zz[s_v.argmin()]), 2), round(float(s_v.min()), 3)]}

# ---------------------------------------------------------------- SwiGLU hidden size
d_ll = 4096
h0 = int(2 * (4 * d_ll) / 3)                            # LLaMA's code: int(2 * hidden / 3) with hidden = 4d
d_ff_ll = 256 * ((h0 + 255) // 256)                    # rounded up to a multiple of 256
out["swiglu"] = {"two_thirds_4d": round(2 * 4 * d_ll / 3, 2), "int": h0, "d_ff": d_ff_ll,
                 "weights_ratio_vs_8d2": round(3 * d_ll * d_ff_ll / (8 * d_ll ** 2), 4)}

# ---------------------------------------------------------------- parameter counts
def count(L, d, V, P=0, d_ff=None, glu=False, bias=True, norm="ln", tied=True, extra=0):
    """Parameters of a decoder- or encoder-style transformer, piece by piece.
       P: learned position table length (0 for rotary); norm: 'ln' (scale and shift, 2d) or 'rms' (scale only, d)."""
    d_ff = d_ff or 4 * d
    nw = 2 * d if norm == "ln" else d
    attn = 4 * d * d + (4 * d if bias else 0)
    ffn = (3 if glu else 2) * d * d_ff + ((d_ff + d) if bias else 0)
    norms = 2 * nw
    block = attn + ffn + norms
    emb = V * d + P * d
    head = 0 if tied else V * d
    total = emb + L * block + nw + head + extra
    return {"attn": attn, "ffn": ffn, "norms": norms, "block": block, "emb": emb, "head": head,
            "final_norm": nw, "extra": extra, "L": L, "d": d, "V": V, "P": P, "d_ff": d_ff, "total": total,
            "attn_all": L * attn, "ffn_all": L * ffn, "norm_all": L * norms + nw,
            "twelve_Ld2": 12 * L * d * d}
gpt2 = count(12, 768, 50257, P=1024)
# BERT-base: post-norm, so one norm after each sublayer (2 per block) plus one after the embeddings instead of a final one;
# extra = token-type table (2 x 768) + pooler (768 x 768 + 768)
bert = count(12, 768, 30522, P=512, extra=2 * 768 + 768 * 768 + 768)
gpt3 = count(96, 12288, 50257, P=2048)
llama = count(32, 4096, 32000, d_ff=d_ff_ll, glu=True, bias=False, norm="rms", tied=False)
assert gpt2["total"] == 124_439_808                    # the released GPT-2 small (124M)
assert bert["total"] == 109_482_240                    # bert-base-uncased with its pooler (110M)
assert gpt2["emb"] == 50257 * 768 + 1024 * 768 == 38_597_376 + 786_432   # 11.1 and 11.4
assert gpt2["attn"] - 4 * 768 == 2_359_296             # 11.3: 4 d^2 weights
out["params"] = {"gpt2": gpt2, "bert": bert, "gpt3": gpt3, "llama": llama}
g = gpt2
out["params"]["gpt2_share"] = {k: round(100 * v / g["total"], 1) for k, v in
                               (("emb", g["emb"]), ("attn", g["attn_all"]), ("ffn", g["ffn_all"]), ("norm", g["norm_all"]))}
out["params"]["gpt2_block_12d2"] = 12 * 768 ** 2
out["params"]["gpt2_block_extra"] = g["block"] - 12 * 768 ** 2
out["params"]["gpt3_share"] = {"emb": round(100 * gpt3["emb"] / gpt3["total"], 2),
                               "blocks": round(100 * gpt3["L"] * gpt3["block"] / gpt3["total"], 2)}
out["params"]["llama_block_share_ffn"] = round(100 * llama["ffn"] / llama["block"], 1)
out["params"]["ffn_share_of_block"] = round(100 * 8 / 12, 1)

# ---------------------------------------------------------------- the depth experiment (same as the Python cell)
def depth(mode, L=24, d=64, n=32, seed=0):
    rng = np.random.default_rng(seed)
    Ws = [(rng.normal(0, np.sqrt(2 / d), (d, 4 * d)), rng.normal(0, np.sqrt(1 / (4 * d)), (4 * d, d))) for _ in range(L)]
    xs = rng.normal(0, 1, (n, d))
    def norm(v):
        m = v.mean(-1, keepdims=True); s = np.sqrt(((v - m) ** 2).mean(-1, keepdims=True) + 1e-5)
        return (v - m) / s, s
    def norm_back(dy, y, s):
        return (dy - dy.mean(-1, keepdims=True) - y * (dy * y).mean(-1, keepdims=True)) / s
    cache, size = [], [float(np.sqrt((xs ** 2).mean()))]
    for A, B in Ws:
        u, s = norm(xs) if mode == "pre" else (xs, None)
        hh = u @ A; aa = np.maximum(hh, 0); ff = aa @ B
        if mode == "post":
            u2, s2 = norm(xs + ff); cache.append((u, s2, u2, hh, aa)); xs = u2
        else:
            cache.append((u, s, None, hh, aa)); xs = xs + ff
        size.append(float(np.sqrt((xs ** 2).mean())))
    rvec = rng.normal(0, 1, d)
    yf, sf = norm(xs)
    gr = norm_back(np.tile(rvec, (n, 1)) / n, yf, sf)
    grads = []
    for (A, B), (u, s, u2, hh, aa) in zip(reversed(Ws), reversed(cache)):
        df = norm_back(gr, u2, s) if mode == "post" else gr
        grads.append(float(np.linalg.norm(aa.T @ df)))
        dx = ((df @ B.T) * (hh > 0)) @ A.T
        gr = gr + norm_back(dx, u, s) if mode == "pre" else df + dx
    return size, grads[::-1]
out["depth"] = {}
for mode in ("res", "post", "pre"):
    size, grads = depth(mode)
    out["depth"][mode] = {"size_out": round(size[-1], 2), "size_12": round(size[12], 2),
                          "g_first": round(grads[0], 1), "g_last": round(grads[-1], 1),
                          "ratio_last_first": round(grads[-1] / grads[0], 2)}

# ---------------------------------------------------------------- figures
svg = {}
cols = ["p-blue", "p-teal", "p-gold", "p-purple", "p-green", "p-orange", "p-rose", "p-slate"]
def box(x, y, w, hgt, cls, label, sub=None, rx=8, txt="h"):
    s = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{hgt}" rx="{rx}"/>'
    if sub:
        s += f'<text class="pt {txt}" x="{x + w / 2}" y="{y + hgt / 2 - 2}" text-anchor="middle">{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 13}" text-anchor="middle">{sub}</text></g>'
    else:
        s += f'<text class="pt {txt}" x="{x + w / 2}" y="{y + hgt / 2 + 5}" text-anchor="middle">{label}</text></g>'
    return s
def arrow(x1, y1, x2, y2, cls="", w=1.8, dash=False):
    ang = math.atan2(y2 - y1, x2 - x1); L = 7
    p1 = (x2 - L * math.cos(ang - 0.42), y2 - L * math.sin(ang - 0.42))
    p2 = (x2 - L * math.cos(ang + 0.42), y2 - L * math.sin(ang + 0.42))
    st = f"stroke-width:{w}" + (";stroke-dasharray:5 4" if dash else "")
    return (f'<g class="{cls}"><line class="ps" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
            f'<path class="pd" d="M{x2:.1f},{y2:.1f} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z"/></g>')
def plus(cx, cy, cls="p-slate", rr=11):
    return (f'<g class="{cls}"><circle class="pf" cx="{cx}" cy="{cy}" r="{rr}"/>'
            f'<line class="ps" x1="{cx - 6}" y1="{cy}" x2="{cx + 6}" y2="{cy}" style="stroke-width:2"/>'
            f'<line class="ps" x1="{cx}" y1="{cy - 6}" x2="{cx}" y2="{cy + 6}" style="stroke-width:2"/></g>')
SUB = lambda base, s: f'{base}<tspan dy="3" style="font-size:.74em">{s}</tspan><tspan dy="-3"></tspan>'

# --- two: attention mixes across tokens, the feed-forward network works on each token alone
rng = np.random.default_rng(115)
M = rng.normal(0, 1, (4, 6))
words = ["the", "cat", "sat", "down"]
p = []
def matrix(x0, y0, Mv, cs=22, cls="p-blue"):
    q = []
    for i in range(Mv.shape[0]):
        for j in range(Mv.shape[1]):
            op = 0.18 + 0.7 * min(1, abs(Mv[i, j]) / 2)
            q.append(f'<g class="{cls if Mv[i, j] > 0 else "p-orange"}"><rect class="pd" x="{x0 + j * cs + 1}" y="{y0 + i * 34 + 6}" width="{cs - 2}" height="22" rx="3" style="opacity:{op:.2f}"/></g>')
    return q
# left panel: attention
xL, y0 = 92, 40
p.append(f'<text class="h" x="10" y="22">Attention: tokens talk to each other</text>')
for i, w in enumerate(words):
    p.append(f'<text class="ink" x="{xL - 10}" y="{y0 + i * 34 + 22}" text-anchor="end">{w}</text>')
p += matrix(xL, y0, M)
ax = xL + 6 * 22 + 26
pairs = [(0, 1), (1, 2), (2, 3), (0, 3), (1, 3), (0, 2)]
for (i, j) in pairs:
    yi, yj = y0 + i * 34 + 17, y0 + j * 34 + 17
    bend = 18 + 10 * (j - i)
    p.append(f'<g class="p-purple"><path class="ps" d="M{ax},{yi} C{ax + bend},{yi} {ax + bend},{yj} {ax},{yj}" style="stroke-width:1.6;opacity:.75"/></g>')
p.append(f'<text class="sm" x="{xL}" y="{y0 + 4 * 34 + 18}">rows mix: each output row is a weighted average of all rows</text>')
# right panel: feed-forward
xR = 432
p.append(f'<g class="f"><text class="h" x="{xR - 50}" y="22">Feed-forward: each token on its own</text>')
for i, w in enumerate(words):
    p.append(f'<text class="ink" x="{xR - 10}" y="{y0 + i * 34 + 22}" text-anchor="end">{w}</text>')
p += matrix(xR, y0, M)
fx = xR + 6 * 22 + 14
for i in range(4):
    yy = y0 + i * 34 + 6
    p.append(arrow(fx, yy + 11, fx + 26, yy + 11, "p-teal", 1.6))
    p.append(f'<g class="p-teal"><rect class="pf" x="{fx + 30}" y="{yy}" width="72" height="22" rx="5"/></g><text class="pt h" x="{fx + 66}" y="{yy + 16}" text-anchor="middle" style="font-size:12px;fill:var(--p-teal)">FFN</text>')
p.append(f'<text class="sm" x="{xR}" y="{y0 + 4 * 34 + 18}">rows stay apart: the same network, applied to every row</text></g>')
svg["two"] = (720, 200, "".join(p))

# --- ffn: d -> 4d -> d
p = []
n_in, n_h, n_out = 4, 16, 4
xi, xh, xo = 120, 360, 600
yin = [54 + k * 34 for k in range(n_in)]; yh = [22 + k * 11 for k in range(n_h)]; yo = [54 + k * 34 for k in range(n_out)]
rng = np.random.default_rng(7)
for a_ in yin:
    for b_ in yh:
        p.append(f'<g class="{"p-blue" if rng.random() > .4 else "p-orange"}"><line class="ps" x1="{xi}" y1="{a_}" x2="{xh}" y2="{b_}" style="stroke-width:.7;opacity:.45"/></g>')
for a_ in yh:
    for b_ in yo:
        p.append(f'<g class="{"p-blue" if rng.random() > .4 else "p-orange"}"><line class="ps" x1="{xh}" y1="{a_}" x2="{xo}" y2="{b_}" style="stroke-width:.7;opacity:.45"/></g>')
for yy in yin: p.append(f'<g class="p-slate"><circle class="pf" cx="{xi}" cy="{yy}" r="9"/></g>')
for k, yy in enumerate(yh):
    on = k % 3 != 1
    p.append(f'<g class="p-teal"><circle class="{"pf" if on else "ps"}" cx="{xh}" cy="{yy}" r="5.5" style="{"" if on else "stroke-width:1.2;opacity:.5"}"/></g>')
for yy in yo: p.append(f'<g class="p-blue"><circle class="pf" cx="{xo}" cy="{yy}" r="9"/></g>')
p.append(f'<text class="h" x="{xi}" y="{yin[-1] + 40}" text-anchor="middle">token in</text><text class="sm" x="{xi}" y="{yin[-1] + 56}" text-anchor="middle">length d</text>')
p.append(f'<text class="h" x="{xh}" y="{yh[-1] + 26}" text-anchor="middle">hidden layer, length 4d</text><text class="sm" x="{xh}" y="{yh[-1] + 42}" text-anchor="middle">hollow: set to zero by ReLU</text>')
p.append(f'<text class="h" x="{xo}" y="{yin[-1] + 40}" text-anchor="middle">token out</text><text class="sm" x="{xo}" y="{yin[-1] + 56}" text-anchor="middle">length d</text>')
p.append(f'<g class="p-teal"><text class="pt h" x="{(xi + xh) / 2}" y="16" text-anchor="middle">{SUB("W", "1")}: d × 4d</text></g>')
p.append(f'<g class="p-blue"><text class="pt h" x="{(xh + xo) / 2}" y="16" text-anchor="middle">{SUB("W", "2")}: 4d × d</text></g>')
svg["ffn"] = (720, 236, "".join(p))

# --- mem: hidden units as key-value pairs
p = []
p.append('<text class="h" x="10" y="22">One hidden unit = one key and one value</text>')
p.append(box(14, 92, 96, 48, "p-slate", "token x", "length d"))
rows = [("unit 1", "k₁", "v₁", 2.4, "p-teal"), ("unit 2", "k₂", "v₂", 0.0, "p-gold"), ("unit 3", "k₃", "v₃", 1.1, "p-purple")]
for k, (nm, kk, vv, act, cl) in enumerate(rows):
    yy = 40 + k * 62
    p.append(arrow(112, 116, 168, yy + 20, "p-slate", 1.4))
    p.append(f'<g class="{cl}"><rect class="pf" x="172" y="{yy}" width="168" height="40" rx="8"/>'
             f'<text class="pt h" x="256" y="{yy + 18}" text-anchor="middle">match x · {kk}</text>'
             f'<text class="sm" x="256" y="{yy + 33}" text-anchor="middle">{kk} = column of {SUB("W", "1")}</text></g>')
    p.append(arrow(342, yy + 20, 380, yy + 20, cl, 1.4))
    p.append(f'<g class="{cl}"><rect class="{"pf" if act > 0 else "ps"}" x="384" y="{yy + 4}" width="70" height="32" rx="6" style="{"" if act > 0 else "stroke-width:1.2"}"/>'
             f'<text class="pt h" x="419" y="{yy + 25}" text-anchor="middle">{act:g}</text></g>')
    p.append(arrow(456, yy + 20, 494, yy + 20, cl, 1.4, dash=act == 0))
    p.append(f'<g class="{cl}"><rect class="pf" x="498" y="{yy}" width="96" height="40" rx="8" style="{"" if act > 0 else "opacity:.35"}"/>'
             f'<text class="pt h" x="546" y="{yy + 18}" text-anchor="middle">{act:g} · {vv}</text>'
             f'<text class="sm" x="546" y="{yy + 33}" text-anchor="middle">{vv} = row of {SUB("W", "2")}</text></g>')
    p.append(arrow(596, yy + 20, 640, 116, cl, 1.4, dash=act == 0))
p.append(plus(652, 116, "p-slate", 13))
p.append(f'<text class="sm" x="652" y="148" text-anchor="middle">sum</text>')
p.append(f'<text class="sm" x="384" y="{40 + 3 * 62 + 6}">after ReLU: how strongly the key matched (0: unit 2 is silent)</text>')
svg["mem"] = (720, 238, "".join(p))

# --- acts: ReLU, GELU, Swish
p = []
xL, xR, yT, yB = 70, 690, 20, 210
zmin, zmax, vmin, vmax = -4, 3, -0.6, 3
X_ = lambda t: xL + (t - zmin) / (zmax - zmin) * (xR - xL)
Y_ = lambda v: yB - (v - vmin) / (vmax - vmin) * (yB - yT)
p.append(f'<line class="axis" x1="{xL}" y1="{Y_(0):.1f}" x2="{xR}" y2="{Y_(0):.1f}"/><line class="axis" x1="{X_(0):.1f}" y1="{yT}" x2="{X_(0):.1f}" y2="{yB}"/>')
for t in range(-4, 4):
    p.append(f'<text class="sm" x="{X_(t):.1f}" y="{yB + 16}" text-anchor="middle">{str(t).replace("-", "−") if t else "0"}</text><line x1="{X_(t):.1f}" y1="{yB}" x2="{X_(t):.1f}" y2="{yB + 4}" style="stroke:var(--gray)"/>')
for v in (1, 2, 3):
    p.append(f'<text class="sm" x="{X_(0) - 8:.1f}" y="{Y_(v) + 4:.1f}" text-anchor="end">{v}</text><line x1="{X_(0) - 3:.1f}" y1="{Y_(v):.1f}" x2="{X_(0) + 3:.1f}" y2="{Y_(v):.1f}" style="stroke:var(--gray)"/>')
ts = np.linspace(zmin, zmax, 281)
for fn, cl, nm, lab in ((lambda t: max(0.0, t), "p-slate", "ReLU", (2.55, 2.85)), (gelu, "p-teal", "GELU", (-3.9, 0.45)), (swish, "p-purple", "Swish", (-3.9, -0.45))):
    pts = " ".join(f"{X_(t):.1f},{Y_(fn(t)):.1f}" for t in ts)
    dash = ";stroke-dasharray:6 4" if nm == "ReLU" else ""
    k_ = ("ReLU", "GELU", "Swish").index(nm); ly = yT + 8 + k_ * 24
    p.append(f'<g class="{cl}"><polyline class="ps" points="{pts}" style="stroke-width:2.6{dash}"/>'
             f'<line class="ps" x1="{xL + 20}" y1="{ly}" x2="{xL + 52}" y2="{ly}" style="stroke-width:2.6{dash}"/>'
             f'<text class="pt h" x="{xL + 60}" y="{ly + 5}">{nm}</text></g>')
gm = out["acts"]["gelu_min"]; sm_ = out["acts"]["swish_min"]
p.append(f'<g class="p-teal"><circle class="pd" cx="{X_(gm[0]):.1f}" cy="{Y_(gm[1]):.1f}" r="3.5"/></g>')
p.append(f'<g class="p-purple"><circle class="pd" cx="{X_(sm_[0]):.1f}" cy="{Y_(sm_[1]):.1f}" r="3.5"/></g>')
p.append(f'<text class="sm" x="{X_(-1.1):.1f}" y="{Y_(-0.52):.1f}" text-anchor="end">small dip below 0</text>')
p.append(f'<line class="axis" x1="{xL}" y1="{yB}" x2="{xR}" y2="{yB}" style="opacity:.4"/><text class="sm" x="{xR}" y="{Y_(0) - 6:.1f}" text-anchor="end">z</text>')
svg["acts"] = (720, 232, "".join(p))

# --- glu: SwiGLU
p = []
p.append(box(14, 78, 92, 48, "p-slate", "token x", "length d"))
p.append(arrow(108, 102, 150, 56, "p-slate", 1.4)); p.append(arrow(108, 102, 150, 150, "p-slate", 1.4))
p.append(box(154, 32, 128, 48, "p-teal", f'x{SUB("W", "1")}', "the gate"))
p.append(box(154, 126, 128, 48, "p-blue", f'x{SUB("W", "3")}', "the value"))
p.append(arrow(284, 56, 318, 56, "p-teal", 1.4))
p.append(box(322, 32, 96, 48, "p-teal", "Swish", "how far open"))
p.append(arrow(420, 56, 470, 92, "p-teal", 1.4)); p.append(arrow(284, 150, 470, 112, "p-blue", 1.4))
p.append(f'<g class="p-gold"><circle class="pf" cx="484" cy="102" r="14"/><text class="pt h" x="484" y="108" text-anchor="middle">×</text></g>')
p.append(arrow(500, 102, 538, 102, "p-gold", 1.4))
p.append(box(542, 78, 76, 48, "p-blue", SUB("W", "2"), "back to d"))
p.append(arrow(620, 102, 654, 102, "p-blue", 1.4))
p.append(f'<text class="h" x="660" y="107">out</text>')
p.append(f'<text class="sm" x="484" y="140" text-anchor="middle">entry by entry</text>')
p.append(f'<text class="sm" x="322" y="196">three matrices instead of two, each with 8d/3 hidden units: still 8d² weights</text>')
svg["glu"] = (720, 206, "".join(p))

# --- stream: the residual stream
p = []
y = 150
p.append(f'<g class="p-slate"><line class="ps" x1="40" y1="{y}" x2="690" y2="{y}" style="stroke-width:5;opacity:.55"/></g>')
p.append(arrow(676, y, 700, y, "p-slate", 3))
p.append(f'<text class="h" x="14" y="{y + 36}">x</text><text class="sm" x="30" y="{y + 36}">token vector in</text>')
p.append(f'<text class="h" x="700" y="{y + 36}" text-anchor="end">out</text>')
subs = [("attention", "p-purple"), ("FFN", "p-teal"), ("attention", "p-purple"), ("FFN", "p-teal")]
for k, (nm, cl) in enumerate(subs):
    cx = 130 + k * 150
    p.append(arrow(cx - 34, y - 6, cx - 34, 92, cl, 1.6))
    p.append(f'<g class="{cl}"><rect class="pf" x="{cx - 60}" y="44" width="104" height="46" rx="8"/><text class="pt h" x="{cx - 8}" y="66" text-anchor="middle">{nm}</text><text class="sm" x="{cx - 8}" y="82" text-anchor="middle">{"block " + str(k // 2 + 1)}</text></g>')
    p.append(arrow(cx + 24, 92, cx + 24, y - 14, cl, 1.6))
    p.append(plus(cx + 24, y, cl))
    p.append(f'<text class="sm" x="{cx - 40}" y="{y - 30}" text-anchor="end" style="font-size:10px">read</text>' if k == 0 else "")
    p.append(f'<text class="sm" x="{cx + 30}" y="{y - 30}" style="font-size:10px">write</text>' if k == 0 else "")
svg["stream"] = (720, 196, "".join(p))

# --- prepost: post-norm (2017) and pre-norm (GPT-2 onward)
p = []
def column(x0, title, sub, pre):
    c = x0 + 110
    q = [f'<text class="h" x="{c}" y="18" text-anchor="middle">{title}</text><text class="sm" x="{c}" y="33" text-anchor="middle">{sub}</text>']
    top = 58 if pre else 98
    q.append(f'<g class="p-slate"><line class="ps" x1="{c}" y1="306" x2="{c}" y2="{top}" style="stroke-width:1.6"/></g>')
    q.append(f'<text class="sm" x="{c + 10}" y="302">in</text>')
    def shortcut(y1, y2):
        q.append(f'<g class="p-slate"><path class="ps" d="M{c},{y1} L{x0 + 200},{y1} L{x0 + 200},{y2} L{c + 12},{y2}" style="stroke-width:1.6"/></g>')
    def bx(yc, h, cl, nm, small=False):
        q.append(box(x0 + 60, yc - h / 2, 100, h, cl, nm, txt="sm" if small else "h"))
    if pre:
        for (yb, nm, cl) in ((286, "attention", "p-purple"), (182, "FFN", "p-teal")):
            shortcut(yb, yb - 90)
            bx(yb - 24, 24, "p-gold", "LayerNorm", True)
            bx(yb - 58, 30, cl, nm)
            q.append(plus(c, yb - 90, "p-slate"))
        bx(58, 24, "p-gold", "final LayerNorm", True)
        q.append(f'<text class="sm" x="{x0 + 166}" y="62">once, after the last block</text>')
    else:
        for (yb, nm, cl) in ((290, "attention", "p-purple"), (186, "FFN", "p-teal")):
            shortcut(yb, yb - 62)
            bx(yb - 28, 30, cl, nm)
            q.append(plus(c, yb - 62, "p-slate"))
            bx(yb - 90, 24, "p-gold", "LayerNorm", True)
    q.append(f'<text class="sm" x="{x0 + 206}" y="244">shortcut</text>')
    return q
p += column(20, "Post-norm (2017)", "normalize after adding", False)
p.append('<g class="f">')
p += column(380, "Pre-norm (GPT-2 onward)", "normalize the branch only", True)
p.append('</g>')
svg["prepost"] = (720, 316, "".join(p))

# --- count: 12 d^2 per block
p = []
unit_w = 42                        # width of one d^2
x0, yb = 30, 60
p.append('<text class="h" x="10" y="22">Weights of one block, in units of d²</text>')
xcur = x0
for nm, n_, cl in (("W_Q", 1, "p-purple"), ("W_K", 1, "p-purple"), ("W_V", 1, "p-purple"), ("W_O", 1, "p-purple"), ("W₁", 4, "p-teal"), ("W₂", 4, "p-teal")):
    lab = nm.replace("_", "")
    if "_" in nm:
        lab = SUB(nm[0], nm[2])
    p.append(f'<g class="{cl}"><rect class="pf" x="{xcur}" y="{yb}" width="{n_ * unit_w - 4}" height="44" rx="6"/><text class="pt h" x="{xcur + (n_ * unit_w - 4) / 2}" y="{yb + 22}" text-anchor="middle">{lab}</text><text class="sm" x="{xcur + (n_ * unit_w - 4) / 2}" y="{yb + 37}" text-anchor="middle">{n_}d²</text></g>')
    xcur += n_ * unit_w
p.append(f'<g class="p-purple"><text class="pt h" x="{x0 + 2 * unit_w}" y="{yb + 66}" text-anchor="middle">attention: 4d²</text></g>')
p.append(f'<g class="p-teal"><text class="pt h" x="{x0 + 8 * unit_w}" y="{yb + 66}" text-anchor="middle">feed-forward: 8d² (two thirds)</text></g>')
p.append(f'<text class="h" x="{xcur + 10}" y="{yb + 28}">= 12d²</text>')
# GPT-2 small, whole model
yb2 = 176
tot = g["total"]
p.append(f'<text class="h" x="10" y="{yb2 - 10}">GPT-2 small, all {tot:,} parameters</text>')
xcur = x0; Wbar = 650
for nm, v, cl in (("embeddings", g["emb"], "p-slate"), ("attention", g["attn_all"], "p-purple"), ("feed-forward", g["ffn_all"], "p-teal")):
    wpx = Wbar * v / tot
    p.append(f'<g class="{cl}"><rect class="pf" x="{xcur:.1f}" y="{yb2}" width="{wpx - 3:.1f}" height="34" rx="5"/><text class="pt h" x="{xcur + wpx / 2:.1f}" y="{yb2 + 22}" text-anchor="middle">{nm} {100 * v / tot:.1f} %</text></g>')
    xcur += wpx
p.append(f'<text class="sm" x="{x0}" y="{yb2 + 52}">layer norms: {g["norm_all"]:,} parameters, {100 * g["norm_all"] / tot:.2f} %, too thin to see</text>')
svg["count"] = (720, 240, "".join(p))

out["svg"] = svg
json.dump(out, open("fig115.json", "w"), indent=None, separators=(",", ":"))

# ---------------------------------------------------------------- paste the figures into the section file
import os, re
SEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "site", "lectures", "ch11", "05-transformer-block.html")
UNITS = {k: k for k in svg}
if os.path.exists(SEC):
    s = open(SEC).read()
    for key, uid in UNITS.items():
        w, hh, body = svg[key]
        a_ = s.index(f'data-id="c11-s05-{uid}"'); b_ = s.index("</section>", a_)
        unit = s[a_:b_]
        m = re.search(r'(<svg class="fig[^"]*" viewBox=")0 0 \d+ \d+(" [^>]*>)(.*?)(</svg>)', unit, re.S)
        unit = unit[:m.start()] + m.group(1) + f"0 0 {w} {hh}" + m.group(2) + body + m.group(4) + unit[m.end():]
        s = s[:a_] + unit + s[b_:]
    open(SEC, "w").write(s)
show = {k: v for k, v in out.items() if k != "svg"}
print(json.dumps(show, indent=1))
