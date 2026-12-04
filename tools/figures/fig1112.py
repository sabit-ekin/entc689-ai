"""Section 11.12 (a tiny GPT from scratch): every number used in the section and its figures.
   Runs fig1112.js with node (the code of the widgets, W.c11lib12 in site/js/widgets-ch11l.js) and checks it:
     numpy    the same forward pass written in NumPy from the exported weights gives the same logits and loss (mask on and off)
     count    the parameter count from the shapes, by formula
     start    the loss of the untrained model against ln V
     entropy  the entropy of the toy language of 11.7 per character, from its word probabilities
     bigram   the character-bigram baseline with add-one smoothing
     scale    the same parameter formula for GPT-2 small (124M) and the shape of GPT-3 175B
   Writes fig1112.json and pastes the figures into site/lectures/ch11/12-tiny-gpt.html:
     arch, shift, shapes, samples, nomask, story, distill
       cd tools/figures && uv run --with numpy python fig1112.py"""
import json
import math
import os
import re
import subprocess
import numpy as np

SIZES = {}
HTML = "../../site/lectures/ch11/12-tiny-gpt.html"
J = json.loads(subprocess.run(["node", "fig1112.js"], capture_output=True, text=True, check=True).stdout)
out = {k: J[k] for k in ("chars", "nParams", "window", "initLoss", "entropy", "bigram", "gradcheck", "look", "animalSlot", "distill")}
V = len(J["chars"])

# ---------------------------------------------------------------- the forward pass in NumPy, from the exported weights
def gelu(z):
    return 0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3)))
def ln(x, g, b):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g + b
def forward(C):
    c, Wd = C["cfg"], {k: np.array(v) for k, v in C["W"].items()}
    d, H, F, T = c["d"], c["H"], c["F"], c["T"]; hd = d // H
    w = lambda k, *s: Wd[k].reshape(*s)
    x = np.array(C["x"]); n = len(x)
    X = w("wte", V, d)[x] + w("wpe", T, d)[:n]
    atts = []
    for l in range(c["L"]):
        h = ln(X, Wd[f"h{l}.ln1.g"], Wd[f"h{l}.ln1.b"])
        q, k_, v = (h @ w(f"h{l}.w{z}", d, d) for z in "qkv")
        O = np.zeros((n, d))
        for hh in range(H):
            s = slice(hh * hd, (hh + 1) * hd)
            S = q[:, s] @ k_[:, s].T / math.sqrt(hd)
            if c["mask"]:
                S = np.where(np.tril(np.ones((n, n))) > 0, S, -np.inf)
            A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
            O[:, s] = A @ v[:, s]; atts.append(A)
        X = X + O @ w(f"h{l}.wo", d, d) + Wd[f"h{l}.bo"]
        h2 = ln(X, Wd[f"h{l}.ln2.g"], Wd[f"h{l}.ln2.b"])
        X = X + gelu(h2 @ w(f"h{l}.w1", d, F) + Wd[f"h{l}.b1"]) @ w(f"h{l}.w2", F, d) + Wd[f"h{l}.b2"]
    logits = ln(X, Wd["lnf.g"], Wd["lnf.b"]) @ w("wout", d, V) + Wd["bout"]
    z = logits - logits.max(1, keepdims=True); logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return logits, -logp[np.arange(n), np.array(C["y"])].mean(), atts
for key in ("check", "checkNoMask"):
    C = J[key]
    lg, loss, atts = forward(C)
    assert np.allclose(lg.ravel(), C["logits"], atol=1e-9), key
    assert abs(loss - C["loss"]) < 1e-12, key
    for a_np, a_js in zip(atts, C["att"]):
        assert np.allclose(a_np.ravel(), np.nan_to_num(a_js), atol=1e-12), key
    out[key + "Loss"] = loss
assert all(J["gradcheck"][k]["worst"] < 2e-6 for k in J["gradcheck"])   # the text says "below 2 × 10^-6"

# ---------------------------------------------------------------- the parameter count by formula
def count(V_, T, d, F, L, tied=False, qkv_bias=False):
    emb = V_ * d + T * d
    block = 3 * d * d + (3 * d if qkv_bias else 0) + d * d + d + d * F + F + F * d + d + 4 * d
    head = 2 * d + (0 if tied else d * V_ + V_)
    return emb, block, head, emb + L * block + head
emb, block, head, tot = count(V, 16, 32, 128, 1)
assert tot == J["nParams"] == 14874
d_ = 32
out["count"] = {"wte": V * d_, "wpe": 16 * d_, "emb": emb, "qkv": 3 * d_ * d_, "proj": d_ * d_ + d_, "ln": 2 * d_,
                "mlp1": d_ * 128 + 128, "mlp2": 128 * d_ + d_, "block": block, "lnf": 2 * d_, "out": d_ * V + V, "total": tot,
                "attn": 3 * d_ * d_ + d_ * d_ + d_ + 2 * d_, "mlp": d_ * 128 + 128 + 128 * d_ + d_ + 2 * d_, "head": head}
# GPT-2 small: 12 blocks, width 768, 12 heads, context 1024, 50,257 tokens, biases on q, k, v, output tied to the token embedding
g2 = count(50257, 1024, 768, 3072, 12, tied=True, qkv_bias=True)[3]
out["scale"] = {"gpt2": g2, "gpt2_ratio": g2 / tot, "gpt3": 175e9, "gpt3_ratio": 175e9 / tot,
                "gpt2_wte": 50257 * 768, "gpt2_wte_share": 50257 * 768 / g2}

# ---------------------------------------------------------------- the start, the floor and the baseline
out["lnV"] = math.log(V)
assert abs(J["initLoss"] - math.log(V)) < 0.05
probs = [[.4, .3, .2, .1], [.5, .25, .25], [.25] * 4]
Hs = sum(-sum(p * math.log(p) for p in r) for r in probs)
lens = (len("the ") * 2 + len(" . ") + sum(p * (len(w) + 1) for p, w in zip(probs[0], ["cat", "dog", "bird", "fox"]))
        + sum(p * (len(a) + len(b) + 2) for p, (a, b) in zip(probs[1], [("sat", "on"), ("ran", "to"), ("looked", "at")]))
        + sum(p * len(w) for p, w in zip(probs[2], ["mat", "tree", "house", "road"])))
assert abs(Hs - J["entropy"]["perSentence"]) < 1e-12 and abs(lens - J["entropy"]["chars"]) < 1e-12
out["entropyWord"] = Hs / 7
def bigram_nll(train, test):
    st = {c: i for i, c in enumerate(J["chars"])}
    C = np.ones((V, V))
    a = [st[c] for c in train]
    for i in range(len(a) - 1): C[a[i], a[i + 1]] += 1
    P = C / C.sum(1, keepdims=True); b = [st[c] for c in test]
    return -np.mean([math.log(P[b[i], b[i + 1]]) for i in range(len(b) - 1)])
for a_, b_, k_ in ((J["langText"], J["langText"], "langTrain"), (J["langText"], J["langVal"], "langVal"),
                   (J["storyTrain"], J["storyTrain"], "storyTrain"), (J["storyTrain"], J["storyVal"], "storyVal")):
    assert abs(bigram_nll(a_, b_) - J["bigram"][k_]) < 1e-12, k_
out["langOnly"] = sorted(set(J["langText"] + J["langVal"]))
out["count21"] = count(len(out["langOnly"]), 16, 32, 128, 1)[3]
out["main"] = {"pos": J["main"]["pos"], "hist": J["main"]["hist"], "samples": J["main"]["samples"], "exact": J["main"]["exact"], "ms": J["main"]["msPerStep"]}
out["nomask"] = J["nomask"]; out["posMain"] = J["main"]["pos"]; out["posNoMask"] = J["nomask"]["pos"]; out["story"] = J["story"]; out["main600"] = J["main600"]
D = J["distill"]["runs"]
out["distill"]["meanHard"] = float(np.mean([r["hard"] for r in D])); out["distill"]["meanSoft"] = float(np.mean([r["soft"] for r in D]))
out["distill"]["gain"] = 1 - out["distill"]["meanSoft"] / out["distill"]["meanHard"]
out["distill"]["ratio"] = J["nParams"] / D[0]["params"]
json.dump(out, open("fig1112.json", "w"), indent=1)

# ---------------------------------------------------------------- figure helpers
def box(x, y, w, hgt, cls, label, sub=None, rx=8, txt_="h", fs=None, sub2=None):
    st = f' style="font-size:{fs}px"' if fs else ""
    s = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{hgt}" rx="{rx}"/>'
    if sub2:
        s += f'<text class="pt {txt_}" x="{x + w / 2}" y="{y + hgt / 2 - 9}" text-anchor="middle"{st}>{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 7}" text-anchor="middle">{sub}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 21}" text-anchor="middle">{sub2}</text></g>'
    elif sub:
        s += f'<text class="pt {txt_}" x="{x + w / 2}" y="{y + hgt / 2 - 2}" text-anchor="middle"{st}>{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 13}" text-anchor="middle">{sub}</text></g>'
    else:
        s += f'<text class="pt {txt_}" x="{x + w / 2}" y="{y + hgt / 2 + 5}" text-anchor="middle"{st}>{label}</text></g>'
    return s
def arrow(x1, y1, x2, y2, cls="p-slate", w=1.8, dash=False):
    ang = math.atan2(y2 - y1, x2 - x1); Lh = 7
    p1 = (x2 - Lh * math.cos(ang - 0.42), y2 - Lh * math.sin(ang - 0.42))
    p2 = (x2 - Lh * math.cos(ang + 0.42), y2 - Lh * math.sin(ang + 0.42))
    st = f"stroke-width:{w}" + (";stroke-dasharray:5 4" if dash else "")
    return (f'<g class="{cls}"><line class="ps" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
            f'<path class="pd" d="M{x2:.1f},{y2:.1f} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z"/></g>')
def txt(x, y, s, cls="", anchor="start", fs=None, weight=None):
    st = []
    if fs: st.append(f"font-size:{fs}px")
    if weight: st.append(f"font-weight:{weight}")
    sty = f' style="{";".join(st)}"' if st else ""
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}"{sty}>{s}</text>'
def ptxt(cls, *a, **k):
    return f'<g class="{cls}">{txt(*a, **k)}</g>'
def mono(x, y, s, cls="ink", anchor="start", fs=13):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}" xml:space="preserve" style="font:500 {fs}px var(--mono)">{s}</text>'
def line(x1, y1, x2, y2, st="stroke:var(--ink-2);stroke-width:1"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
def path(pts, cls, w=2.6, dash=None):
    d = "".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    st = f"stroke-width:{w}" + (f";stroke-dasharray:{dash}" if dash else "")
    return f'<g class="{cls}"><path class="ps" d="{d}" style="{st}"/></g>'
def rect(x, y, w, hgt, cls, kind="pf", rx=3, extra=""):
    return f'<g class="{cls}"><rect class="{kind}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{hgt:.1f}" rx="{rx}"{extra}/></g>'
def wrap(t, n=15, rows=4):
    out_, cur = [], ""
    for w in t.split(" "):
        while len(w) > n:
            if cur: out_.append(cur); cur = ""
            out_.append(w[:n]); w = w[n:]
        if len(cur) + len(w) + (1 if cur else 0) > n:
            out_.append(cur); cur = w
        else:
            cur = (cur + " " + w) if cur else w
    out_.append(cur)
    return [r for r in out_ if r][:rows]
def vis(c):
    return "␣" if c == " " else c
svg = {}

# ---------------------------------------------------------------- arch: what we build
p = []
p.append(box(10, 92, 92, 64, "p-slate", "16 characters", "&#8220;the dog ran …&#8221;", fs=13))
p.append(arrow(104, 124, 124, 124))
p.append(box(126, 70, 128, 108, "p-blue", "Embeddings", "token: 26 × 32", fs=14, sub2="position: 16 × 32"))
p.append(ptxt("p-blue", 190, 194, "11.1 and 11.4", "pt sm", "middle"))
p.append(arrow(256, 124, 276, 124))
p.append(f'<g class="p-slate"><rect class="pf" x="278" y="18" width="250" height="212" rx="12" style="fill:none;stroke-dasharray:6 4"/></g>')
p.append(ptxt("p-slate", 403, 38, "one transformer block (11.5)", "pt", "middle", 13, 700))
p.append(box(300, 50, 206, 66, "p-purple", "Causal self-attention", "2 heads, each 16 wide", fs=14, sub2="layer norm first; 11.2 and 11.3"))
p.append(box(300, 134, 206, 66, "p-teal", "Feed-forward network", "32 → 128 → 32, GELU", fs=14, sub2="layer norm first; 11.5"))
p.append(arrow(403, 116, 403, 132))
p.append(txt(403, 218, "each adds its output to its input (residual)", "sm", "middle"))
p.append(arrow(530, 124, 550, 124))
p.append(box(552, 70, 112, 108, "p-orange", "Output", "layer norm,", fs=14, sub2="32 → 26 scores"))
p.append(ptxt("p-orange", 608, 194, "softmax: 11.7", "pt sm", "middle"))
p.append(arrow(666, 124, 684, 124))
p.append(f'<g class="p-green"><rect class="pd" x="686" y="96" width="8" height="56" rx="2"/><rect class="pd" x="697" y="110" width="8" height="42" rx="2" style="opacity:.6"/><rect class="pd" x="708" y="132" width="8" height="20" rx="2" style="opacity:.4"/></g>')
p.append(txt(701, 172, "next", "sm", "middle")); p.append(txt(701, 185, "character", "sm", "middle"))
p.append(txt(369, 254, f"{out['count']['total']:,} parameters in all, every one of them trained by the code on this page", "ink", "middle", 13.5, 700))
svg["arch"] = "".join(p); SIZES["arch"] = (738, 266)

# ---------------------------------------------------------------- shift: inputs and targets
xw, yw = J["window"]["x"], J["window"]["y"]
p = []; cw, x0 = 40, 96
p.append(ptxt("p-blue", 10, 50, "input x", "pt h", "start", 14)); p.append(ptxt("p-orange", 10, 128, "target y", "pt h", "start", 14))
for i, (a, b) in enumerate(zip(xw, yw)):
    X = x0 + i * cw
    p.append(rect(X + 2, 30, cw - 4, 30, "p-blue", rx=5)); p.append(mono(X + cw / 2, 51, vis(a), anchor="middle", fs=15))
    p.append(rect(X + 2, 108, cw - 4, 30, "p-orange", rx=5)); p.append(mono(X + cw / 2, 129, vis(b), anchor="middle", fs=15))
    p.append(arrow(X + cw / 2, 62, X + cw / 2, 104, "p-slate", 1.4))
p.append(mono(x0 + 16 * cw + 6, 129, "…", "sm"))
p.append(txt(10, 89, "predicts", "sm"))
svg["shift"] = "".join(p); SIZES["shift"] = (760, 146)

# ---------------------------------------------------------------- shapes: the forward pass, shape by shape
p = []
x = 34; yc = 108
specs = [("text", "16 characters", "p-slate", 14, 96), ("embedded", "16 × 32", "p-blue", 48, 96), ("Q, K, V", "16 × 32 each", "p-purple", 48, 96),
         ("weights", "16 × 16 per head", "p-purple", 96, 96), ("mixed", "16 × 32", "p-purple", 48, 96), ("feed-forward", "16 × 128 hidden", "p-teal", 132, 96),
         ("block out", "16 × 32", "p-teal", 48, 96), ("scores", "16 × 26", "p-orange", 39, 96)]
gap = (720 - 34 - 18 - sum(s[3] for s in specs)) / (len(specs) - 1)
for i, (name, sh, cls, w, h) in enumerate(specs):
    if name == "weights":
        cell = 96 / 16
        p.append(rect(x, yc - 48, 96, 96, cls, rx=2))
        pts = []
        for r in range(16):
            pts += [(x + (r + 1) * cell, yc - 48 + r * cell), (x + (r + 1) * cell, yc - 48 + (r + 1) * cell)]
        d = f"M{x:.1f},{yc - 48:.1f} " + " ".join(f"L{a:.1f},{b:.1f}" for a, b in pts) + f" L{x:.1f},{yc + 48:.1f} Z"
        p.append(f'<g class="{cls}"><path class="pd" d="{d}" style="opacity:.55"/></g>')
        p.append(txt(x + 70, yc - 22, "masked", "sm", "middle"))
    else:
        p.append(rect(x, yc - h / 2, w, h, cls, rx=3))
    p.append(ptxt(cls, x + w / 2, yc + 66, name, "pt", "middle", 12.5, 700))
    p.append(txt(x + w / 2, yc + 82, sh, "sm", "middle"))
    if i < len(specs) - 1:
        p.append(arrow(x + w + 3, yc, x + w + gap - 3, yc, "p-slate", 1.4))
    x += w + gap
p.append(txt(360, 22, "One window through the model: 16 rows all the way, one per position; only the width of a row changes", "ink", "middle", 13, 700))
svg["shapes"] = "".join(p); SIZES["shapes"] = (720, 204)

# ---------------------------------------------------------------- samples: what the model writes as it trains
p = []; hist = {h["s"]: h for h in J["main"]["hist"]}
rows = [0, 50, 100, 150, 250, 1500]
p.append(txt(16, 20, "step", "sm")); p.append(txt(78, 20, "loss on new text", "sm")); p.append(txt(190, 20, "what it writes after “the”", "sm"))
for i, s in enumerate(rows):
    y = 46 + i * 34; cls = ["p-rose", "p-orange", "p-gold", "p-teal", "p-blue", "p-green"][i]
    p.append(rect(10, y - 18, 700, 28, cls, rx=6))
    p.append(ptxt(cls, 20, y, f"{s:,}", "pt h", "start", 14))
    p.append(txt(128, y, f"{hist[s]['v']:.2f}", "ink", "middle", 13))
    p.append(mono(190, y, J["main"]["samples"][str(s)][4:].rstrip(), fs=13))
p.append(txt(360, 254, "One run with a fixed seed; another seed writes different sentences.", "sm", "middle"))
svg["samples"] = "".join(p); SIZES["samples"] = (720, 262)

# ---------------------------------------------------------------- nomask: the loss at each position, with and without the mask
p = []
cx, cy, cwid, ch_ = 64, 34, 400, 160
lo, hi = math.log10(0.0005), math.log10(2)
Y = lambda v: cy + ch_ - ch_ * (math.log10(max(v, 0.0005)) - lo) / (hi - lo)
p.append(f'<rect x="{cx}" y="{cy}" width="{cwid}" height="{ch_}" style="fill:none;stroke:var(--line)"/>')
for v in (0.001, 0.01, 0.1, 1):
    p.append(line(cx, Y(v), cx + cwid, Y(v), "stroke:var(--line);stroke-dasharray:2 4")); p.append(txt(cx - 6, Y(v) + 4, f"{v:g}", "sm", "end"))
bw_ = cwid / 16
for t in range(16):
    xm = cx + t * bw_
    p.append(rect(xm + 3, Y(out["posMain"][t]), bw_ / 2 - 3, cy + ch_ - Y(out["posMain"][t]), "p-blue", "pd", rx=1.5))
    p.append(rect(xm + bw_ / 2, Y(out["posNoMask"][t]), bw_ / 2 - 3, cy + ch_ - Y(out["posNoMask"][t]), "p-rose", "pd", rx=1.5))
    if t % 3 == 0 or t == 15: p.append(txt(xm + bw_ / 2, cy + ch_ + 15, str(t + 1), "sm", "middle"))
p.append(txt(cx + cwid / 2, cy + ch_ + 31, "position in the window", "sm", "middle"))
p.append(f'<text class="sm" x="16" y="{cy + ch_ / 2}" text-anchor="middle" transform="rotate(-90 16 {cy + ch_ / 2})">loss on new text (log scale)</text>')
Hc = J["entropy"]["perChar"]
p.append(f'<g class="p-green"><line class="ps" x1="{cx}" x2="{cx + cwid}" y1="{Y(Hc):.1f}" y2="{Y(Hc):.1f}" style="stroke-width:1.6;stroke-dasharray:6 4"/></g>')
p.append(ptxt("p-green", cx + cwid - 4, Y(Hc) - 6, f"entropy {Hc:.3f}", "pt sm", "end"))
p.append(rect(cx, 8, 12, 12, "p-blue", "pd", rx=2)); p.append(txt(cx + 16, 18, "with the mask", "sm"))
p.append(rect(cx + 120, 8, 12, 12, "p-rose", "pd", rx=2)); p.append(txt(cx + 136, 18, "without: it copies the next character", "sm"))
p.append(ptxt("p-rose", 490, 40, "Without the mask, at step 700:", "pt h", "start", 13.5))
for i, row in enumerate(wrap(J["nomask"]["sample"][4:], 14)):
    p.append(mono(490, 66 + i * 20, row, fs=13.5))
p.append(txt(490, 162, "Nothing lies ahead to copy, and", "sm")); p.append(txt(490, 176, "its own garbage fills the context:", "sm"))
p.append(txt(490, 190, f"{J['nomask']['nSamples'] - J['nomask']['nSentence']} of {J['nomask']['nSamples']} samples (steps 200 to 1,000)", "sm")); p.append(txt(490, 204, "hold no complete sentence.", "sm"))
svg["nomask"] = "".join(p); SIZES["nomask"] = (720, 236)

# ---------------------------------------------------------------- story: too little text
p = []
cx, cy, cwid, ch_ = 64, 20, 400, 180
X = lambda s: cx + cwid * s / 1500
Y = lambda v: cy + ch_ - ch_ * min(v, 4.2) / 4.2
p.append(f'<rect x="{cx}" y="{cy}" width="{cwid}" height="{ch_}" style="fill:none;stroke:var(--line)"/>')
for v in (0, 1, 2, 3, 4):
    p.append(line(cx, Y(v), cx + cwid, Y(v), "stroke:var(--line);stroke-dasharray:2 4")); p.append(txt(cx - 6, Y(v) + 4, str(v), "sm", "end"))
for s in (0, 500, 1000, 1500):
    p.append(txt(X(s), cy + ch_ + 15, f"{s:,}", "sm", "middle"))
p.append(txt(cx + cwid / 2, cy + ch_ + 31, "training step", "sm", "middle"))
p.append(f'<text class="sm" x="16" y="{cy + ch_ / 2}" text-anchor="middle" transform="rotate(-90 16 {cy + ch_ / 2})">loss (nats per character)</text>')
bv = J["bigram"]["storyVal"]
p.append(f'<g class="p-slate"><line class="ps" x1="{cx}" x2="{cx + cwid}" y1="{Y(bv):.1f}" y2="{Y(bv):.1f}" style="stroke-width:1.6;stroke-dasharray:6 4"/></g>')
p.append(ptxt("p-slate", cx + cwid - 4, Y(bv) + 15, f"bigram on new text {bv:.2f}", "pt sm", "end"))
p.append(path([(X(h["s"]), Y(h["v"])) for h in J["story"]["hist"]], "p-orange", 2.4))
p.append(path([(X(h["s"]), Y(h["t"])) for h in J["story"]["hist"]], "p-blue", 2.4))
p.append(ptxt("p-orange", X(700), Y(3.15), "new text", "pt", "start", 12.5, 700))
p.append(ptxt("p-blue", X(700), Y(0.3) - 10, "training text", "pt", "start", 12.5, 700))
p.append(ptxt("p-blue", 490, 40, "After 1,500 steps it writes:", "pt h", "start", 13.5))
for i, row in enumerate(wrap(J["story"]["sample"].strip(), 16)):
    p.append(mono(490, 66 + i * 20, row, fs=13.5))
p.append(txt(490, 162, "a sentence of the story,", "sm")); p.append(txt(490, 176, "word for word, again and again", "sm"))
svg["story"] = "".join(p); SIZES["story"] = (720, 236)

# ---------------------------------------------------------------- distill: soft targets for a small student
p = []
A = J["animalSlot"]; truth = [0.4, 0.3, 0.2, 0.1]; names = ["cat", "dog", "bird", "fox"]
p.append(txt(170, 20, "What follows “… mat . the”?", "ink", "middle", 13.5, 700))
groups = [("one-hot label", "p-slate", [1, 0, 0, 0]), ("teacher", "p-blue", [A[c] for c in "cdbf"]), ("true language", "p-green", truth)]
bw, base, top = 14, 196, 50
for k, nm in enumerate(names):
    gx = 34 + k * 80
    for j, (lab, cls, vals) in enumerate(groups):
        hgt = (base - top) * vals[k]
        p.append(rect(gx + j * (bw + 3), base - hgt, bw, hgt, cls, "pd", rx=2))
    p.append(txt(gx + 25, base + 16, nm, "ink", "middle", 12.5))
p.append(line(24, base, 338, base))
for j, (lab, cls, _) in enumerate(groups):
    p.append(rect(36 + j * 104, 222, 12, 12, cls, "pd", rx=2)); p.append(txt(52 + j * 104, 232, lab, "sm"))
for k, nm in enumerate(names):
    v = A["cdbf"[k]]
    p.append(ptxt("p-blue", 34 + k * 80 + bw + 3 + bw / 2, base - (base - top) * v - 5, f"{v:.2f}", "pt sm", "middle"))
# right: four students
p.append(txt(540, 20, f"Student of {D[0]['params']:,} parameters, 400 steps", "ink", "middle", 13.5, 700))
lo, hi = 0.30, 0.48
Yb = lambda v: 196 - 146 * (v - lo) / (hi - lo)
for v in (0.30, 0.35, 0.40, 0.45):
    p.append(line(410, Yb(v), 700, Yb(v), "stroke:var(--line);stroke-dasharray:2 4")); p.append(txt(404, Yb(v) + 4, f"{v:.2f}", "sm", "end"))
for k, r in enumerate(D):
    gx = 452 + k * 68
    p.append(f'<g class="p-slate"><line class="ps" x1="{gx}" x2="{gx}" y1="{Yb(r["hard"]):.1f}" y2="{Yb(r["soft"]):.1f}" style="stroke-width:2"/></g>')
    p.append(f'<g class="p-slate"><circle class="pd" cx="{gx}" cy="{Yb(r["hard"]):.1f}" r="6"/></g>')
    p.append(f'<g class="p-blue"><circle class="pd" cx="{gx}" cy="{Yb(r["soft"]):.1f}" r="6"/></g>')
    p.append(txt(gx, 212, f"seed {r['seed']}", "sm", "middle"))
p.append(f'<g class="p-slate"><circle class="pd" cx="436" cy="228" r="6"/></g>'); p.append(txt(446, 232, "plain labels", "sm"))
p.append(f'<g class="p-blue"><circle class="pd" cx="546" cy="228" r="6"/></g>'); p.append(txt(556, 232, "teacher's probabilities", "sm"))
p.append(f'<text class="sm" x="362" y="123" text-anchor="middle" transform="rotate(-90 362 123)">loss on new text</text>')
svg["distill"] = "".join(p); SIZES["distill"] = (720, 242)

# ---------------------------------------------------------------- the text must hold these numbers; paste
if not os.path.exists(HTML):
    print("no HTML yet"); raise SystemExit
html = open(HTML).read()
Cn, M, E, B = out["count"], out["main"], J["entropy"], J["bigram"]
need = [
    f"{Cn['total']:,}", f"{Cn['wte']:,}", f"{Cn['wpe']:,}", f"{Cn['qkv']:,}", f"{Cn['proj']:,}", f"{Cn['mlp1']:,}", f"{Cn['mlp2']:,}",
    f"{Cn['out']:,}", f"{Cn['block']:,}", f"{Cn['emb']:,}",
    f"{out['lnV']:.3f}", f"{J['initLoss']:.3f}", f"{E['perChar']:.3f}", f"{E['chars']:.2f}", f"{E['perSentence']:.3f}",
    f"{B['langVal']:.2f}", f"{B['storyVal']:.2f}", f"{J['langTrainChars']:,}", f"{J['langValChars']:,}",
    f"{M['exact']['1500']['v']:.3f}", f"{M['exact']['1500']['t']:.3f}",
    f"{J['nomask']['hist'][-1]['t']:.2f}", f"{J['story']['best']['v']:.2f}", f"step {J['story']['best']['s']}",
    f"{J['story']['hist'][-1]['v']:.1f}", f"{J['storyTrainChars']}",
    f"{out['distill']['meanHard']:.3f}", f"{out['distill']['meanSoft']:.3f}", f"{out['distill']['gain'] * 100:.0f}%",
    f"{D[0]['params']:,}", f"{out['distill']['ratio']:.0f}",
    f"{A['c']:.2f}", f"{A['d']:.2f}", f"{A['b']:.2f}", f"{A['f']:.2f}",
    f"{out['scale']['gpt2']:,}", f"{out['scale']['gpt2_ratio']:,.0f}", f"{out['scale']['gpt3_ratio'] / 1e6:.0f} million",
    f"{out['scale']['gpt2_wte_share'] * 100:.0f}%",
    f"{J['look']['the cat sat ']['top'][0][1] * 100:.1f}%", f"{out['count21']:,}", f"{Cn['mlp1'] + Cn['mlp2']:,}",
    f"{out['posMain'][0]:.2f}", f"{out['posNoMask'][-1]:.2f}", f"{max(out['posNoMask'][:15]):.3f}", f"{out['posMain'][5]:.2f}",
    f"{J['main']['hist'][2]['v']:.2f}", f"{J['main']['hist'][4]['v']:.2f}", f"{J['story']['hist'][-1]['t']:.2f}",
    "below \\(2 \\times 10^{-6}\\)", f"{J['nomask']['nSentence']} of {J['nomask']['nSamples']}",
]
missing = [n_ for n_ in need if n_ not in html]
if missing:
    print("NOT IN THE TEXT:", missing)
for key, body in svg.items():
    uid = f'data-id="c11-s12-{key}"'
    i = html.find(uid)
    if i < 0:
        print("no unit for", key); continue
    j = html.find("</section>", i)
    seg = html[i:j]
    m = re.search(r'(<svg class="fig[^"]*" viewBox=")0 0 (\d+) (\d+)(" [^>]*>)(.*?)(</svg>)', seg, re.S)
    assert m, key
    w_, h_ = SIZES.get(key, (m.group(2), m.group(3)))
    seg = seg[:m.start()] + m.group(1) + f"0 0 {w_} {h_}" + m.group(4) + body + m.group(6) + seg[m.end():]
    html = html[:i] + seg + html[j:]
open(HTML, "w").write(html)
print("pasted:", ", ".join(svg))
