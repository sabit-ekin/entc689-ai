"""Section 11.7 (pretraining): every number used in the section and its figures.
   Writes fig117.json and pastes the figures into site/lectures/ch11/07-pretraining.html:
     toy      the toy language "the ANIMAL VERB PREP the PLACE ." (16 words, 48 sentences): its entropy per token,
              the best bigram model, ln 16; the worked example "the dog ran to the tree ."; the chain-rule product.
              The same numbers come out of W.c11lib7 in site/js/widgets-ch11g.js (checked with node below).
     head     GPT-2 small: ln V and the size of the output matrix
     compute  6ND for GPT-3 and Llama 3 405B against the papers; GPU-hours at 400 TFLOP/s
     scaling  Kaplan et al. (2020) power law; the Chinchilla loss fit as refitted by Besiroglu et al. (2024):
              Gopher and Chinchilla, the optimum at Chinchilla's budget and at Llama 3's
     moe      DeepSeek-V3 active share and compute
     svg      the figures (free, chain, lmhead, loss, data, clean, tokens, laws, moe, recipe)
       cd tools/figures && uv run --with numpy python fig117.py"""
import json
import math
import re
import subprocess
from itertools import product
import numpy as np

SIZES = {}   # figure sizes that differ from the viewBox in the HTML

HTML = "../../site/lectures/ch11/07-pretraining.html"
out = {}

# ---------------------------------------------------------------- the toy language
ANIM = {"cat": .4, "dog": .3, "bird": .2, "fox": .1}
VERB = {"sat": ("on", .5), "ran": ("to", .25), "looked": ("at", .25)}
PLACE = {"mat": .25, "tree": .25, "house": .25, "road": .25}
SENTS = [(["the", a, v, VERB[v][0], "the", x, "."], ANIM[a] * VERB[v][1] * PLACE[x]) for a, v, x in product(ANIM, VERB, PLACE)]
H = -sum(p * math.log(p) for _, p in SENTS) / 7
big = {}
for w, p in SENTS:
    for a, b in zip(["<s>"] + w[:-1], w):
        big.setdefault(a, {}).setdefault(b, 0.0)
        big[a][b] += p
big = {c: {k: v / sum(d.values()) for k, v in d.items()} for c, d in big.items()}
Hb = -sum(p * sum(math.log(big[a][b]) for a, b in zip(["<s>"] + w[:-1], w)) for w, p in SENTS) / 7
EXW = "the dog ran to the tree .".split()
ex_true = [1, .3, .25, 1, 1, .25, 1]
ex_big = [big[a][b] for a, b in zip(["<s>"] + EXW[:-1], EXW)]
lt, lb = -np.log(ex_true), -np.log(ex_big)
out["toy"] = {"H": H, "PPL": math.exp(H), "Hbig": Hb, "PPLbig": math.exp(Hb), "lnV": math.log(16),
              "ex_true": np.round(lt, 3).tolist(), "ex_true_sum": lt.sum(), "ex_true_mean": lt.mean(), "ex_true_ppl": math.exp(lt.mean()),
              "ex_big_p": [round(v, 4) for v in ex_big], "ex_big": np.round(lb, 3).tolist(), "ex_big_sum": lb.sum(), "ex_big_mean": lb.mean(),
              "ex_big_ppl": math.exp(lb.mean()), "product": float(np.prod(ex_true)), "gap": lb.sum() - lt.sum()}
T = out["toy"]
assert abs(T["gap"] - 2 * math.log(2)) < 1e-12

# node: the widget library must give the same numbers
js = subprocess.run(["node", "-e", """
require('../../site/js/widgets-ch11g.js'); const L = Widgets.c11lib7;
const s = w => L.lossOf(w.split(' '), 'true').reduce((a, r) => a + r.loss, 0);
const b = w => L.lossOf(w.split(' '), 'bigram').reduce((a, r) => a + r.loss, 0);
const o = L.optimum(6 * 70e9 * 1.4e12);
console.log(JSON.stringify({H: L.H_TRUE, Hb: L.H_BIG, ex: s('the dog ran to the tree .'), exb: b('the dog ran to the tree .'),
  oN: o.N, oD: o.D, oL: o.L, chin: L.lossND(70e9, 1.4e12), gopher: L.lossND(280e9, 300e9)}));"""], capture_output=True, text=True, check=True)
J = json.loads(js.stdout)

# ---------------------------------------------------------------- GPT-2 head, surprisal points
out["head"] = {"lnV": math.log(50257), "Wo": 768 * 50257}
out["surp"] = {p: -math.log(p) for p in (0.5, 0.1, 0.01)}
out["bits_per_nat"] = 1 / math.log(2)

# ---------------------------------------------------------------- compute
gpt3, llama = 6 * 175e9 * 300e9, 6 * 405e9 * 15.6e12
hours = 3.8e25 / (4e14 * 3600)
out["compute"] = {"gpt3": gpt3, "llama": llama, "gpu_hours_M": hours / 1e6, "years": hours / (24 * 365.25),
                  "ratio": 3.8e25 / 3.14e23, "err_gpt3_pct": 100 * abs(gpt3 - 3.14e23) / 3.14e23, "err_llama_pct": 100 * abs(llama - 3.8e25) / 3.8e25}

# ---------------------------------------------------------------- scaling
E, A, B, a, b = 1.8172, 482.01, 2085.43, 0.3478, 0.3658
L = lambda N, D: E + A / N ** a + B / D ** b
def optimum(C):
    Ns = np.logspace(7, 14, 700001); Ds = C / (6 * Ns); l = L(Ns, Ds); i = l.argmin()
    return Ns[i], Ds[i], l[i]
Cc = 6 * 70e9 * 1.4e12
oN, oD, oL = optimum(Cc)
lN, lD, lL = optimum(3.8e25)
KAPLAN = [("N", 0.076, 8.8e13), ("D", 0.095, 5.4e13), ("C", 0.050, 3.1e8)]   # Kaplan et al. (2020), eqs. 1.1-1.3
out["kaplan"] = {k: {"alpha": a, "c": c, "step10": 10 ** -a} for k, a, c in KAPLAN}
out["kaplan"]["pfday_flops"] = 1e15 * 86400
out["scaling"] = {"kaplan_10x": 10 ** -0.076, "C_gopher": 6 * 280e9 * 300e9, "C_chin": Cc, "L_gopher": L(280e9, 300e9), "L_chin": L(70e9, 1.4e12),
                  "opt_N": oN, "opt_D": oD, "opt_ratio": oD / oN, "opt_L": oL, "llama_N": lN, "llama_D": lD,
                  "llama8b_ratio": 15e12 / 8e9, "growth_gpt3_llama3": 15.6e12 / 300e9}
S = out["scaling"]
assert abs(J["H"] - H) < 1e-12 and abs(J["Hb"] - Hb) < 1e-12 and abs(J["ex"] - T["ex_true_sum"]) < 1e-12 and abs(J["exb"] - T["ex_big_sum"]) < 1e-12
assert abs(J["chin"] - S["L_chin"]) < 1e-12 and abs(J["gopher"] - S["L_gopher"]) < 1e-12
assert abs(J["oN"] / oN - 1) < 2e-3 and abs(J["oL"] - oL) < 1e-6, (J, oN, oL)

# ---------------------------------------------------------------- mixture of experts
out["moe"] = {"share_pct": 100 * 37 / 671, "C": 6 * 37e9 * 14.8e12, "dense_ratio": 671 / 37}
json.dump(out, open("fig117.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- the text must say what was computed
html = open(HTML).read()
f3 = lambda v: f"{v:.3f}"
e3 = lambda v: f"{v / 10 ** math.floor(math.log10(v)):.2f} \\cdot 10^{{{math.floor(math.log10(v))}}}"
M = out["moe"]; Cp = out["compute"]
need = [
    f"0, {T['ex_true'][1]:.3f}, {T['ex_true'][2]:.3f}, 0, 0, {T['ex_true'][5]:.3f}, 0", f"Sum {f3(T['ex_true_sum'])}",
    f"\\mathcal{{L}} = {f3(T['ex_true_sum'])} / 7 = {f3(T['ex_true_mean'])}", f"e^{{{f3(T['ex_true_mean'])}}} = {f3(T['ex_true_ppl'])}",
    f"-\\ln 0.01875 = {f3(T['ex_true_sum'])}", f"-\\ln 0.15 = {T['ex_big'][1]:.3f}", f"-\\ln 0.125 = {T['ex_big'][5]:.3f}",
    f"Sum {f3(T['ex_big_sum'])}", f"\\mathcal{{L}} = {f3(T['ex_big_mean'])}", f"perplexity {f3(T['ex_big_ppl'])}",
    f"\\ln 16 = {f3(T['lnV'])}", f"<td>{f3(T['Hbig'])}</td><td>{T['PPLbig']:.2f}</td>", f"<td>{f3(T['H'])}</td><td>{T['PPL']:.2f}</td>",
    f"{f3(T['H'])} nats per token", f"just above {f3(T['Hbig'])}", f"never reaches {f3(T['H'])}",
    f"38{{,}}597{{,}}376", f"ln 50,257 = {out['head']['lnV']:.2f}", f"\\ln 2 = {out['surp'][0.5]:.3f}", f"1/\\ln 2 = {out['bits_per_nat']:.3f}",
    f"{e3(Cp['gpt3'])}", f"{e3(Cp['llama'])}", f"= {Cp['gpu_hours_M']:.1f}\\) million GPU-hours", f"about {round(Cp['years'], -2):,.0f} years",
    f"about {round(Cp['ratio'], -1):.0f} times", f"10^{{-0.076}} = {S['kaplan_10x']:.3f}", f"10^{{-0.095}} = {out['kaplan']['D']['step10']:.3f}", f"10^{{-0.050}} = {out['kaplan']['C']['step10']:.3f}", "8.64 \\cdot 10^{19}",
    f"\\({e3(S['C_gopher'])}\\)", f"\\({e3(S['C_chin'])}\\)", f"<td>{S['L_gopher']:.3f}</td>", f"<td>{S['L_chin']:.3f}</td>",
    f"{S['opt_N'] / 1e9:.0f} billion parameters on {S['opt_D'] / 1e12:.2f} trillion tokens, {S['opt_ratio']:.1f} tokens per parameter",
    f"{S['llama8b_ratio']:,.0f} per parameter", f"1{{,}}875", f"grew {S['growth_gpt3_llama3']:.0f} times",
    f"37 billion, {M['share_pct']:.1f} %", f"{e3(M['C'])}", f"{M['dense_ratio']:.0f} times less",
]
assert Cp["err_gpt3_pct"] < 1 and Cp["err_llama_pct"] < 1
missing = [n for n in need if n not in html]
if missing:
    print("NOT IN THE TEXT:", missing)

# ---------------------------------------------------------------- figure helpers
def box(x, y, w, hgt, cls, label, sub=None, rx=8, txt="h", fs=None):
    st = f' style="font-size:{fs}px"' if fs else ""
    s = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{hgt}" rx="{rx}"/>'
    if sub:
        s += f'<text class="pt {txt}" x="{x + w / 2}" y="{y + hgt / 2 - 2}" text-anchor="middle"{st}>{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 13}" text-anchor="middle">{sub}</text></g>'
    else:
        s += f'<text class="pt {txt}" x="{x + w / 2}" y="{y + hgt / 2 + 5}" text-anchor="middle"{st}>{label}</text></g>'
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
def line(x1, y1, x2, y2, st="stroke:var(--ink-2);stroke-width:1"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
sup = lambda e: "".join("⁰¹²³⁴⁵⁶⁷⁸⁹⁻"["0123456789-".index(c)] for c in str(e))

svg = {}

# ---------------------------------------------------------------- free labels
p = []
IN = ["&lt;s&gt;", "the", "dog", "ran", "to", "the", "tree"]
TG = ["the", "dog", "ran", "to", "the", "tree", "."]
x0, bw, gap = 40, 70, 12
p.append(txt(x0 - 10, 52, "target", "sm", "end")); p.append(txt(x0 - 10, 172, "input", "sm", "end"))
for k in range(7):
    x = x0 + k * (bw + gap)
    p.append(box(x, 150, bw, 36, "p-blue", IN[k], fs=14))
    p.append(box(x, 30, bw, 36, "p-teal", TG[k], fs=14))
    p.append(arrow(x + bw / 2, 146, x + bw / 2, 72, "p-slate", 1.6))
    p.append(txt(x + bw / 2, 114, f"t = {k + 1}", "sm", "middle"))
xr = x0 + 7 * (bw + gap) + 4
p.append(f'<g class="p-gold"><rect class="pf" x="{xr}" y="40" width="{712 - xr}" height="136" rx="10"/></g>')
p.append(txt((xr + 712) / 2, 78, "7 tokens", "pt h", "middle", 15).replace('class="pt h"', 'class="h"'))
p.append(txt((xr + 712) / 2, 100, "= 7 examples", "", "middle", 13))
p.append(txt((xr + 712) / 2, 126, "Llama 3:", "", "middle", 13))
p.append(txt((xr + 712) / 2, 145, "15.6 trillion", "h", "middle", 14))
p.append(txt((xr + 712) / 2, 163, "examples", "", "middle", 13))
p.append(txt(360, 218, "the input is the text shifted right by one; the label at each position is the next token", "sm", "middle"))
svg["free"] = "".join(p)

# ---------------------------------------------------------------- chain rule product
p = []
P = ex_true
p.append(txt(8, 52, "p(the dog ran to the tree .) =", "h", "start", 14))
xs = 232
for k in range(7):
    x = xs + k * 58
    cl = "p-teal" if P[k] == 1 else "p-orange"
    p.append(box(x, 30, 44, 32, cl, f"{P[k]:g}", fs=14))
    p.append(txt(x + 22, 82, TG[k], "sm", "middle"))
    if k < 6: p.append(txt(x + 51, 52, "×", "h", "middle", 14))
p.append(txt(xs + 7 * 58 - 6, 52, f"= {T['product']:g}", "h", "start", 14))
p.append(txt(360, 110, f"−ln of the product = sum of the losses = {T['ex_true_sum']:.3f}", "sm", "middle"))
svg["chain"] = "".join(p)

# ---------------------------------------------------------------- language-model head
p = []
p.append(box(16, 40, 40, 150, "p-blue", "", rx=6)); p.append(txt(36, 30, "hₜ", "h", "middle", 14))
p.append(txt(36, 208, "768", "sm", "middle"))
p.append(txt(80, 120, "×", "h", "middle", 20))
p.append(box(104, 40, 200, 150, "p-purple", "Wₒ", sub="768 × 50,257", rx=6, fs=16))
p.append(txt(204, 208, "the language-model head (tied to E in GPT-2)", "sm", "middle"))
p.append(txt(328, 120, "=", "h", "middle", 20))
p.append(box(350, 100, 150, 40, "p-gold", "zₜ: 50,257 logits", fs=13, rx=6))
p.append(arrow(504, 120, 540, 120, "p-slate", 1.6)); p.append(txt(522, 108, "softmax", "sm", "middle"))
hts = [70, 44, 26, 16, 10, 7, 5, 3]
for k, hh in enumerate(hts):
    cl = "p-teal" if k == 1 else "p-slate"
    p.append(f'<g class="{cl}"><rect class="pd" x="{548 + k * 19}" y="{190 - hh * 1.6:.1f}" width="14" height="{hh * 1.6:.1f}" rx="2" style="opacity:{1 if k == 1 else .45}"/></g>')
p.append(line(544, 190, 712, 190))
p.append(txt(630, 208, "probabilities, sum = 1", "sm", "middle"))
p.append(f'<g class="p-teal">{txt(576, 64, "true next token", "pt", "start", 12, 700)}</g>')
p.append(arrow(590, 70, 573, 112, "p-teal", 1.4))
p.append(txt(630, 236, "loss = −ln p(true token)", "h", "middle", 13))
svg["lmhead"] = "".join(p)

# ---------------------------------------------------------------- −ln p
p = []
ox, oy, W_, H_ = 70, 200, 600, 175
X = lambda v: ox + W_ * v
Y = lambda v: oy - H_ * v / 5
for v in range(0, 6):
    p.append(line(ox, Y(v), ox + W_, Y(v), "stroke:var(--line);stroke-width:1")); p.append(txt(ox - 8, Y(v) + 4, str(v), "sm", "end"))
for v in (0, 0.25, 0.5, 0.75, 1):
    p.append(txt(X(v), oy + 18, f"{v:g}", "sm", "middle"))
p.append(txt(ox + W_ / 2, oy + 34, "p, the probability the model gave to the token that actually came next", "sm", "middle"))
p.append(txt(22, oy - H_ / 2, "loss −ln p", "sm", "middle").replace("<text", f'<text transform="rotate(-90 22 {oy - H_ / 2})"'))
ps = np.linspace(0.0068, 1, 300)
d = "".join(f"{'M' if i == 0 else 'L'}{X(v):.1f},{Y(-math.log(v)):.1f}" for i, v in enumerate(ps))
p.append(f'<g class="p-rose"><path class="ps" d="{d}" style="stroke-width:2.6"/></g>')
for v, cl in ((1, "p-teal"), (0.5, "p-green"), (0.25, "p-gold"), (0.1, "p-orange"), (0.01, "p-rose")):
    l = -math.log(v)
    p.append(f'<g class="{cl}"><circle class="pd" cx="{X(v):.1f}" cy="{Y(l):.1f}" r="5"/></g>')
    lab = f"p = {v:g}: {l:.2f}" if v < 1 else "p = 1: 0"
    p.append(txt(X(v) + (10 if v < 0.9 else -10), Y(l) - 8, lab, "ink", "start" if v < 0.9 else "end", 12, 700))
svg["loss"] = "".join(p)

# ---------------------------------------------------------------- LLaMA data mixture
p = []
MIX = [("CommonCrawl", 67.0, 1.10, "web pages, 2017–2020", "p-blue"), ("C4", 15.0, 1.06, "a cleaned web crawl", "p-teal"),
       ("GitHub", 4.5, 0.64, "code", "p-purple"), ("Wikipedia", 4.5, 2.45, "20 languages", "p-green"),
       ("Books", 4.5, 2.23, "Gutenberg, Books3", "p-gold"), ("ArXiv", 2.5, 1.06, "scientific papers", "p-orange"),
       ("StackExchange", 2.0, 1.03, "questions and answers", "p-rose")]
x0, sc = 150, 6.3
p.append(txt(x0, 16, "share of training tokens", "sm", "start")); p.append(txt(712, 16, "times read", "sm", "end"))
for k, (nm, sh, ep, desc, cl) in enumerate(MIX):
    y = 26 + k * 32
    p.append(txt(x0 - 10, y + 18, nm, "ink", "end", 13, 600))
    p.append(f'<g class="{cl}"><rect class="pd" x="{x0}" y="{y + 4}" width="{sh * sc:.1f}" height="20" rx="3"/></g>')
    p.append(txt(x0 + sh * sc + 8, y + 18, f"{sh:g} %", "ink", "start", 12, 700))
    if sh > 50:
        p.append(f'<text x="{x0 + 10}" y="{y + 18}" text-anchor="start" style="fill:var(--surface);font-size:12px;font-weight:600">{desc}</text>')
    else:
        p.append(txt(x0 + sh * sc + 58 if sh > 10 else x0 + 70, y + 18, desc, "sm", "start"))
    p.append(txt(712, y + 18, f"{ep:.2f}×", "ink", "end", 12, 600))
p.append(txt(360, 262, "LLaMA, about 1.4 trillion tokens (Touvron et al., 2023, Table 1)", "sm", "middle"))
svg["data"] = "".join(p)

# ---------------------------------------------------------------- FineWeb pipeline
p = []
STEPS = [("Common Crawl", "96 snapshots", "p-slate"), ("Extract text", "from HTML", "p-blue"), ("URL and language", "English only", "p-teal"),
         ("Quality filters", "repetition, too short", "p-green"), ("Deduplicate", "MinHash, per snapshot", "p-gold"),
         ("More filters", "C4 and custom", "p-orange"), ("Anonymize", "email, IP addresses", "p-purple")]
n = len(STEPS); bw = 92; g = (712 - 8 - n * bw) / (n - 1)
for k, (nm, sub, cl) in enumerate(STEPS):
    x = 8 + k * (bw + g); h = 150 - k * 12; y = 30 + (150 - h) / 2
    p.append(f'<g class="{cl}"><rect class="pf" x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{h}" rx="8"/></g>')
    words = nm.split(" ")
    if len(words) > 1 and len(nm) > 11:
        p.append(f'<g class="{cl}">{txt(x + bw / 2, 100, words[0], "pt h", "middle", 12.5)}{txt(x + bw / 2, 116, " ".join(words[1:]), "pt h", "middle", 12.5)}</g>')
    else:
        p.append(f'<g class="{cl}">{txt(x + bw / 2, 108, nm, "pt h", "middle", 12.5)}</g>')
    if k < n - 1: p.append(arrow(x + bw + 1, 105, x + bw + g - 1, 105, "p-slate", 1.4))
    for j, part in enumerate(sub.split(", ") if len(sub) > 14 else [sub]):
        p.append(txt(x + bw / 2, 206 + j * 14, part + ("," if j == 0 and len(sub) > 14 and "," in sub else ""), "sm", "middle"))
p.append(box(560, 4, 150, 22, "p-maroon", "→ 15 trillion tokens", fs=12, rx=6).replace('class="p-maroon"', 'class="p-blue"'))
svg["clean"] = "".join(p)

# ---------------------------------------------------------------- tokens over time
p = []
TOK = [("BERT", 2018, 3.3e9, "p-teal", True), ("GPT-3", 2020, 300e9, "p-blue", False), ("Chinchilla", 2022, 1.4e12, "p-green", False),
       ("LLaMA 65B", 2023, 1.4e12, "p-purple", False), ("DeepSeek-V3", 2024, 14.8e12, "p-orange", False), ("Llama 3 405B", 2024, 15.6e12, "p-rose", False)]
x0, x1 = 170, 640
XL = lambda v: x0 + (x1 - x0) * (math.log10(v) - 9) / 5
for e in range(9, 15):
    p.append(line(XL(10 ** e), 14, XL(10 ** e), 222, "stroke:var(--line);stroke-width:1"))
    p.append(txt(XL(10 ** e), 240, f"10{sup(e)}", "sm", "middle"))
p.append(txt((x0 + x1) / 2, 256, "training tokens (log scale)", "sm", "middle"))
for k, (nm, yr, v, cl, words) in enumerate(TOK):
    y = 20 + k * 34
    p.append(txt(x0 - 10, y + 17, f"{nm} ({yr})", "ink", "end", 13, 600))
    st = ' style="fill:none;stroke-dasharray:5 3;stroke-width:1.8"' if words else ""
    p.append(f'<g class="{cl}"><rect class="{"ps" if words else "pd"}" x="{x0}" y="{y + 3}" width="{XL(v) - x0:.1f}" height="22" rx="3"{st}/></g>')
    lab = f"{v / 1e12:g} trillion" if v >= 1e12 else f"{v / 1e9:g} billion"
    p.append(txt(XL(v) + 8, y + 18, lab + (" words" if words else ""), "ink", "start", 12, 700))
svg["tokens"] = "".join(p)

# ---------------------------------------------------------------- Kaplan power laws: three panels (N, D, C)
p = []
def supx(e):
    return "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] if ch.isdigit() else "⁻" for ch in str(e))
oy, H_, PW = 214, 150, 178
LY0, LY1 = math.log10(2), math.log10(7)
YL = lambda l: oy - H_ * (math.log10(l) - LY0) / (LY1 - LY0)
PANELS = [("N", "parameters N", 5, 9, [5, 6, 7, 8, 9], "p-blue", "8.8·10¹³"),
          ("D", "data D (tokens)", 7, 10, [7, 8, 9, 10], "p-teal", "5.4·10¹³"),
          ("C", "compute C (PF-days)", -8, 1, [-8, -5, -2, 1], "p-purple", "3.1·10⁸")]
for k, (key, lab, e0, e1, ticks, cl, cst) in enumerate(PANELS):
    ox = 64 + k * (PW + 50)
    al, cc = out["kaplan"][key]["alpha"], out["kaplan"][key]["c"]
    X = lambda v, ox=ox, e0=e0, e1=e1: ox + PW * (math.log10(v) - e0) / (e1 - e0)
    Lf = lambda v, al=al, cc=cc: (cc / v) ** al
    for l in (2, 3, 4, 5, 7):
        p.append(line(ox, YL(l), ox + PW, YL(l), "stroke:var(--line);stroke-width:1"))
        if k == 0: p.append(txt(ox - 7, YL(l) + 4, f"{l:g}", "sm", "end"))
    for e in ticks:
        p.append(txt(X(10.0 ** e), oy + 17, f"10{supx(e)}", "sm", "middle"))
    p.append(txt(ox + PW / 2, oy + 33, lab, "sm", "middle"))
    d = "".join(f"{'M' if i == 0 else 'L'}{X(v):.1f},{YL(Lf(v)):.1f}" for i, v in enumerate(np.logspace(e0, e1, 50)))
    p.append(f'<g class="{cl}"><path class="ps" d="{d}" style="stroke-width:2.8"/></g>')
    # the 10x step in the middle of the range
    v1 = 10.0 ** ((e0 + e1) / 2 - 0.5); v2 = 10 * v1
    p.append(f'<g class="{cl}"><circle class="pd" cx="{X(v1):.1f}" cy="{YL(Lf(v1)):.1f}" r="4.5"/><circle class="pd" cx="{X(v2):.1f}" cy="{YL(Lf(v2)):.1f}" r="4.5"/>'
             f'<line class="ps" x1="{X(v1):.1f}" y1="{YL(Lf(v1)):.1f}" x2="{X(v2):.1f}" y2="{YL(Lf(v1)):.1f}" style="stroke-width:1.2;stroke-dasharray:4 3"/>'
             f'<line class="ps" x1="{X(v2):.1f}" y1="{YL(Lf(v1)):.1f}" x2="{X(v2):.1f}" y2="{YL(Lf(v2)):.1f}" style="stroke-width:1.2;stroke-dasharray:4 3"/></g>')
    p.append(f'<g class="{cl}">{txt(ox + PW - 2, YL(7) + 16, f"10 × {key}: loss × {out["kaplan"][key]["step10"]:.3f}", "pt", "end", 12, 700)}</g>')
    p.append(f'<g class="{cl}">{txt(ox + PW / 2, 40, f"L = ({cst} / {key})<tspan dy=\"-6\" style=\"font-size:.72em\">{al:.3f}</tspan>", "pt h", "middle", 13.5)}</g>')
p.append(txt(18, oy - H_ / 2, "test loss (log scale)", "sm", "middle").replace("<text", f'<text transform="rotate(-90 18 {oy - H_ / 2})"'))
p.append(txt(360, 268, "Kaplan et al. (2020), equations 1.1 to 1.3; compute in PF-days (10¹⁵ FLOP/s for a day)", "sm", "middle"))
SIZES["laws"] = (720, 276)
svg["laws"] = "".join(p)

# ---------------------------------------------------------------- mixture of experts
p = []
p.append(box(10, 104, 86, 42, "p-blue", "token x", fs=14))
p.append(arrow(98, 125, 138, 125, "p-slate", 1.6))
p.append(box(140, 98, 96, 54, "p-gold", "router", sub="scores 8 experts", fs=15))
active = {2: "g₁", 5: "g₂"}
for k in range(8):
    y = 8 + k * 29
    on = k in active
    cl = "p-purple" if on else "p-slate"
    st = "" if on else ' style="opacity:.45"'
    p.append(f'<g class="{cl}"{st}><rect class="pf" x="330" y="{y}" width="150" height="24" rx="6"/>{txt(405, y + 17, f"expert {k + 1} (FFN)", "pt h", "middle", 12)}</g>')
    p.append(arrow(238, 125, 326, y + 12, cl if on else "p-slate", 1.8 if on else 0.8, dash=not on))
    if on:
        p.append(f'<g class="p-purple">{txt(300, y + 6 if k < 4 else y + 28, active[k], "pt h", "middle", 13)}</g>')
        p.append(arrow(482, y + 12, 556, 125, "p-purple", 1.8))
p.append(f'<g class="p-teal"><circle class="pf" cx="574" cy="125" r="17"/>{txt(574, 131, "+", "pt h", "middle", 18)}</g>')
p.append(arrow(592, 125, 620, 125, "p-slate", 1.6))
p.append(box(622, 104, 92, 42, "p-teal", "output", fs=14))
p.append(txt(574, 172, "g₁ · FFN₃(x) + g₂ · FFN₆(x)", "sm", "middle"))
p.append(txt(574, 212, "6 of 8 experts do no work", "sm", "middle")); p.append(txt(574, 228, "for this token", "sm", "middle"))
svg["moe"] = "".join(p)

# ---------------------------------------------------------------- Llama 3 learning-rate schedule
p = []
ox, oy, W_, H_ = 80, 170, 610, 140
STEPS_T, WARM, PEAK, END = 1.2e6, 8000, 8e-5, 8e-7
def lr(s):
    if s < WARM: return PEAK * s / WARM
    return END + 0.5 * (PEAK - END) * (1 + math.cos(math.pi * (s - WARM) / (STEPS_T - WARM)))
XS = lambda s: ox + W_ * s / STEPS_T
YLr = lambda v: oy - H_ * v / PEAK
for v in (0, 2e-5, 4e-5, 6e-5, 8e-5):
    p.append(line(ox, YLr(v), ox + W_, YLr(v), "stroke:var(--line);stroke-width:1"))
    p.append(txt(ox - 8, YLr(v) + 4, "0" if v == 0 else f"{v * 1e5:g}·10⁻⁵", "sm", "end"))
for s in (0, 3e5, 6e5, 9e5, 1.2e6):
    p.append(txt(XS(s), oy + 18, f"{s / 1e6:g}M" if s else "0", "sm", "middle"))
p.append(txt(ox + W_ / 2, oy + 34, "training step", "sm", "middle"))
ss = [0, WARM / 2, WARM] + list(np.linspace(WARM, STEPS_T, 200))
d = "".join(f"{'M' if i == 0 else 'L'}{XS(s):.1f},{YLr(lr(s)):.1f}" for i, s in enumerate(ss))
p.append(f'<g class="p-blue"><path class="ps" d="{d}" style="stroke-width:2.6"/></g>')
p.append(f'<g class="p-orange">{txt(XS(WARM) + 22, YLr(PEAK) + 38, "warm-up: 8,000 steps", "pt", "start", 12, 700)}{txt(XS(WARM) + 22, YLr(PEAK) + 55, "up to 8·10⁻⁵ (too short to see)", "pt", "start", 12, 700)}</g>')
p.append(f'<g class="p-blue">{txt(XS(9.5e5), YLr(lr(9.5e5)) - 14, "cosine decay to 8·10⁻⁷", "pt", "start", 12, 700)}</g>')
p.append(txt(ox + W_, 16, "AdamW · batch 4M → 8M → 16M tokens · up to 16,384 H100 GPUs", "sm", "end"))
svg["recipe"] = "".join(p)

# ---------------------------------------------------------------- paste
SIZES.update({"loss": (720, 242)})
for key, body in svg.items():
    uid = f'data-id="c11-s07-{key}"'
    i = html.find(uid)
    assert i >= 0, key
    j = html.find("</section>", i)
    seg = html[i:j]
    m = re.search(r'(<svg class="fig[^"]*" viewBox=")0 0 (\d+) (\d+)(" [^>]*>)(.*?)(</svg>)', seg, re.S)
    assert m, key
    w_, h_ = SIZES.get(key, (m.group(2), m.group(3)))
    seg = seg[:m.start()] + m.group(1) + f"0 0 {w_} {h_}" + m.group(4) + body + m.group(6) + seg[m.end():]
    html = html[:i] + seg + html[j:]
open(HTML, "w").write(html)
print("pasted:", ", ".join(svg))
print(json.dumps({k: out[k] for k in ("toy", "compute", "scaling", "moe")}, default=float)[:1800])
