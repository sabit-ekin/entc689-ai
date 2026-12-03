"""Section 11.8 (fine-tuning, instruction tuning and alignment): every number used in the section and its figures.
   Writes fig118.json and pastes the figures into site/lectures/ch11/08-fine-tuning.html:
     sft      the worked example "Capital of France?": loss with and without the prompt masked
     mem      bytes per parameter for mixed-precision Adam; full fine-tuning, LoRA and QLoRA of a 70B model
     lora     LoRA parameter counts: one 4,096 x 4,096 matrix, a 7B model (32 layers, W_q and W_v), GPT-3 175B with r = 4
     bt       Bradley-Terry worked example
     dpo      DPO worked example (beta = 0.1, as in Llama 3)
     distill  a knowledge-distillation example (teacher and student logits for three classes)
     widgets  W.c11lib8 in site/js/widgets-ch11h.js, run with node: forgetting, LoRA (checked against numpy's SVD), the beta toy
     svg      the figures (pipe, spectrum, mask, mem, lora, rlhf, bt, hack, dpo, distill, kinds, qlora: the LoRA family, rlaif)
       cd tools/figures && uv run --with numpy python fig118.py"""
import json
import math
import os
import re
import subprocess
import numpy as np

SIZES = {}   # figure sizes that differ from the viewBox in the HTML
HTML = "../../site/lectures/ch11/08-fine-tuning.html"
out = {}
sig = lambda z: 1 / (1 + math.exp(-z))

# ---------------------------------------------------------------- SFT loss with the prompt masked
TOK = ["&lt;|user|&gt;", "Capital", "of", "France", "?", "&lt;|assistant|&gt;", "Paris", ".", "&lt;|end|&gt;"]
P = [None, 0.002, 0.3, 0.05, 0.4, 0.9, 0.7, 0.8, 0.6]          # the model's probability of each token, given the ones before
MASK = [0, 0, 0, 0, 0, 0, 1, 1, 1]
loss = [None if p is None else -math.log(p) for p in P]
resp = [l for l, m in zip(loss, MASK) if m]
allp = [l for l in loss if l is not None]
out["sft"] = {"loss": [None if l is None else round(l, 3) for l in loss], "resp_sum": sum(resp), "resp_mean": sum(resp) / len(resp),
              "all_sum": sum(allp), "all_mean": sum(allp) / len(allp), "prompt_sum": sum(allp) - sum(resp),
              "prompt_share": (sum(allp) - sum(resp)) / sum(allp)}

# ---------------------------------------------------------------- memory
BYTES = {"weights (bf16)": 2, "gradients (bf16)": 2, "master copy (fp32)": 4, "Adam m (fp32)": 4, "Adam v (fp32)": 4}
bpp = sum(BYTES.values())
N70 = 70e9
out["mem"] = {"bpp": bpp, "full70_GB": N70 * bpp / 1e9, "gpus80": N70 * bpp / 80e9, "full7_GB": 7e9 * bpp / 1e9,
              "lora70_GB": N70 * 2 / 1e9, "qlora70_GB": N70 * 0.5 / 1e9, "qlora65_GB": 65e9 * 0.5 / 1e9, "infer70_GB": N70 * 2 / 1e9}
assert bpp == 16

# ---------------------------------------------------------------- LoRA counts
d, r = 4096, 8
lay = {"full": d * d, "lora": 2 * d * r}
lay["ratio"] = lay["full"] / lay["lora"]
m7 = 2 * d * r * 2 * 32                          # W_q and W_v in each of 32 layers
g3 = 2 * 12288 * 4 * 2 * 96                      # GPT-3: d = 12,288, 96 layers, r = 4 on W_q and W_v
out["lora"] = {"layer": lay, "model7": m7, "model7_pct": 100 * m7 / 7e9, "model7_state_MB": m7 * 16 / 1e6,
               "gpt3": g3, "gpt3_MB": g3 * 2 / 1e6, "gpt3_ratio": 175e9 / g3}

# ---------------------------------------------------------------- Bradley-Terry
rw, rl = 1.2, 0.4
out["bt"] = {"p": sig(rw - rl), "loss": -math.log(sig(rw - rl)), "p_rev": sig(rl - rw), "loss_rev": -math.log(sig(rl - rw)), "ln2": math.log(2)}

# ---------------------------------------------------------------- DPO
beta = 0.1
lw_t, lw_r, ll_t, ll_r = -12.0, -14.0, -15.0, -13.0   # log-probabilities of the chosen (w) and rejected (l) answers
uw, ul = lw_t - lw_r, ll_t - ll_r
margin = beta * (uw - ul)
out["dpo"] = {"uw": uw, "ul": ul, "margin": margin, "sig": sig(margin), "loss": -math.log(sig(margin)), "start": math.log(2),
              "weight": sig(-margin), "rw_impl": beta * uw, "rl_impl": beta * ul}

# ---------------------------------------------------------------- distillation
zT, zS, T, alpha = np.array([3.2, 2.1, -1.4]), np.array([1.5, 0.8, -2.0]), 2.0, 0.5
soft = lambda z, t: np.exp(z / t) / np.exp(z / t).sum()
pT, pS, pT1, pS1 = soft(zT, T), soft(zS, T), soft(zT, 1), soft(zS, 1)
LCE = float(-np.log(pS1[0]))                       # the true class is science; cross-entropy of the student at T = 1
KL = float(np.sum(pT * np.log(pT / pS)))
out["distill"] = {"pT": pT.round(3).tolist(), "pS": pS.round(3).tolist(), "pT1": pT1.round(3).tolist(), "pS1": pS1.round(3).tolist(),
                  "CE": LCE, "ceterm": (1 - alpha) * LCE,
                  "KL": KL, "term": alpha * T ** 2 * KL, "L": (1 - alpha) * LCE + alpha * T ** 2 * KL}

# ---------------------------------------------------------------- the widget library, run with node
js = subprocess.run(["node", "-e", """
require('../../site/js/widgets-ch11h.js'); const L = Widgets.c11lib8;
const f = (lr, mix) => { const h = L.forgetRun(lr, mix, 300); return [h[0], h[300]]; };
const lo = []; for (let r = 1; r <= 8; r++) { const m = L.Lora(r, 1187); for (let s = 0; s < L.LORA_STEPS; s++) m.step(L.LORA_LR); lo.push([m.errRel(), L.floorRel(r)]); }
const bs = {}; [0.05, 0.7, 20].forEach(b => bs[b] = L.betaStats(b));
const grid = []; for (let k = 0; k <= 400; k++) { const b = 10 ** (-2 + 4 * k / 400), s = L.betaStats(b); grid.push([b, s.rm, s.q, s.kl]); }
console.log(JSON.stringify({f1: f(1, 0), f1m: f(1, 0.2), f01: f(0.1, 0), DW: L.DW, SV: L.SV, lo, bs, grid, ANS: L.ANS, FLOW: L.FLOW}));"""],
                    capture_output=True, text=True, check=True)
J = json.loads(js.stdout)
sv = np.linalg.svd(np.array(J["DW"]), compute_uv=False)
assert np.allclose(sv, J["SV"], atol=1e-9), "Jacobi SVD differs from numpy"
nrm = np.sqrt((sv ** 2).sum())
floors = [float(np.sqrt((sv[k:] ** 2).sum()) / nrm) for k in range(1, 9)]
assert np.allclose(floors, [x[1] for x in J["lo"]], atol=1e-9)
assert all(e >= f - 1e-9 for e, f in J["lo"])
G = np.array(J["grid"])
# the animation c11flow: a 7B model, LoRA r = 8 on W_q and W_v of 32 layers (the counts above)
FL = J["FLOW"]
assert FL["nA"] == out["lora"]["model7"] and FL["full"]["mem"] == 7e9 * 16 and FL["full"]["file"] == 7e9 * 2
assert FL["lora"]["mem"] == 7e9 * 2 + out["lora"]["model7"] * 16 and FL["lora"]["file"] == out["lora"]["model7"] * 2
out["flow"] = {"lora_mem_GB": FL["lora"]["mem"] / 1e9, "lora_file_MB": FL["lora"]["file"] / 1e6, "state_MB": out["lora"]["model7_state_MB"]}
ib = int(G[:, 2].argmax())
out["widgets"] = {"forget_lr1": J["f1"], "forget_lr1_mix20": J["f1m"], "forget_lr01": J["f01"], "sv": sv.round(3).tolist(),
                  "lora": J["lo"], "beta": J["bs"], "best_q": G[ib, 2], "best_beta": G[ib, 0], "best_kl": G[ib, 3]}
# the toy optimum agrees with a direct numerical maximization of E[r] - beta KL
ref = np.array([a["ref"] for a in J["ANS"]]); rr = np.array([a["rm"] for a in J["ANS"]])
for b in (0.3, 0.7, 3):
    p = ref * np.exp(rr / b); p /= p.sum()
    obj = lambda q: q @ rr - b * np.sum(q * np.log(q / ref))
    rng = np.random.default_rng(0)
    for _ in range(2000):
        q = p * np.exp(0.05 * rng.normal(size=5)); q /= q.sum()
        assert obj(q) <= obj(p) + 1e-12
json.dump(out, open("fig118.json", "w"), indent=1, default=float)

f3 = lambda v: f"{v:.3f}"
S, Mm, Lo, B, Dp, Ds, Wg = out["sft"], out["mem"], out["lora"], out["bt"], out["dpo"], out["distill"], out["widgets"]
print(json.dumps({k: out[k] for k in ("sft", "mem", "lora", "bt", "dpo", "distill")}, default=float))
print("forget", Wg["forget_lr1"], Wg["forget_lr1_mix20"], Wg["forget_lr01"])
print("lora", [[round(a, 4), round(b, 4)] for a, b in Wg["lora"]], "sv", Wg["sv"][:5])
print("beta", {k: {kk: (round(vv, 3) if not isinstance(vv, list) else [round(x, 3) for x in vv]) for kk, vv in v.items()} for k, v in Wg["beta"].items()},
      "best", round(Wg["best_q"], 3), round(Wg["best_beta"], 3), round(Wg["best_kl"], 3))

# ---------------------------------------------------------------- figure helpers
def box(x, y, w, hgt, cls, label, sub=None, rx=8, txt="h", fs=None, sub2=None):
    st = f' style="font-size:{fs}px"' if fs else ""
    s = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{hgt}" rx="{rx}"/>'
    if sub2:
        s += f'<text class="pt {txt}" x="{x + w / 2}" y="{y + hgt / 2 - 9}" text-anchor="middle"{st}>{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 7}" text-anchor="middle">{sub}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 21}" text-anchor="middle">{sub2}</text></g>'
    elif sub:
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
def path(pts, cls, w=2.6, dash=None):
    d = "".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    st = f"stroke-width:{w}" + (f";stroke-dasharray:{dash}" if dash else "")
    return f'<g class="{cls}"><path class="ps" d="{d}" style="{st}"/></g>'

svg = {}

# ---------------------------------------------------------------- pipe: three stages
p = []
cols = [(8, "p-blue", "Pretraining", "next-token loss", ["trillions of tokens of text", "result: a base model"]),
        (196, "p-teal", "Supervised fine-tuning", "imitate good answers", ["thousands to millions of", "prompt–answer pairs"]),
        (384, "p-purple", "Preference tuning", "RLHF or DPO", ["people or AI pick the", "better of two answers"])]
for x, c, t, s, lines in cols:
    p.append(box(x, 40, 172, 64, c, t, s, fs=14))
    for k, l in enumerate(lines):
        p.append(txt(x + 86, 128 + 17 * k, l, "sm", "middle"))
for x in (180, 368, 556):
    p.append(arrow(x + 1, 72, x + 15, 72, "p-slate", 2.2))
p.append(box(574, 40, 138, 64, "p-gold", "Assistant", "follows instructions", fs=14))
p.append(txt(643, 128, "ChatGPT, Claude,", "sm", "middle")); p.append(txt(643, 145, "Llama 3 Instruct …", "sm", "middle"))
p.append(f'<g class="p-blue">{line(8, 178, 180, 178, "stroke:var(--pc);stroke-width:2")}{txt(94, 198, "11.7", "pt", "middle", 13, 700)}</g>')
p.append(f'<g class="p-purple">{line(196, 178, 556, 178, "stroke:var(--pc);stroke-width:2")}{txt(376, 198, "this section: post-training", "pt", "middle", 13, 700)}</g>')
p.append(txt(8, 22, "compute: almost all of it", "sm")); p.append(txt(196, 22, "compute: a small fraction of pretraining", "sm"))
svg["pipe"] = "".join(p)

# ---------------------------------------------------------------- spectrum
p = []
p.append(arrow(30, 110, 700, 110, "p-slate", 2.4))
items = [(70, "p-blue", "Prompting", "no weights change"), (190, "p-teal", "Few-shot examples", "no weights change"),
         (320, "p-green", "Retrieval (RAG)", "no weights change"), (450, "p-gold", "LoRA, adapters", "≈ 0.1 % of weights"),
         (565, "p-orange", "Full fine-tuning", "all weights"), (660, "p-rose", "Continued pretraining", "")]
for k, (x, c, t, s) in enumerate(items):
    y = 70 if k % 2 == 0 else 52
    p.append(f'<g class="{c}"><circle class="pd" cx="{x}" cy="110" r="7"/>{line(x, 103, x, y + 6, "stroke:var(--pc);stroke-width:1.4")}'
             f'{txt(x if k < 5 else 712, y, t, "pt", "middle" if k < 5 else "end", 13, 700)}</g>')
    if k < 5:
        p.append(txt(x, 165 if k % 2 == 0 else 183, s, "sm", "middle"))
p.append(txt(712, 181, "all weights, lots of text", "sm", "end"))
p.append(f'<g class="p-slate">{txt(130, 24, "change the input", "pt", "middle", 12, 700)}{line(50, 30, 340, 30, "stroke:var(--pc)")}'
         f'{txt(560, 24, "change the weights: more data, more compute", "pt", "middle", 12, 700)}{line(420, 30, 700, 30, "stroke:var(--pc)")}</g>')
svg["spectrum"] = "".join(p)

# ---------------------------------------------------------------- SFT mask
p = []
ws = [max(40, 7.0 * len(re.sub("&[a-z]+;", "x", t)) + 16) for t in TOK]
x0, xs = 112, []
x = x0
for w in ws:
    xs.append(x); x += w + 6
rows = [("token", 30), ("p", 80), ("counted?", 118), ("−ln p", 156)]
for lab, y in rows:
    p.append(txt(100, y + 5, lab, "ink", "end", 12, 600))
for k, (t, w, xk) in enumerate(zip(TOK, ws, xs)):
    c = "p-teal" if MASK[k] else "p-slate"
    p.append(f'<g class="{c}"><rect class="pf" x="{xk:.1f}" y="12" width="{w:.1f}" height="34" rx="7"/>'
             f'{txt(xk + w / 2, 34, t, "pt h", "middle", 12)}</g>')
    p.append(txt(xk + w / 2, 85, "–" if P[k] is None else f"{P[k]:g}", "", "middle", 12))
    p.append(f'<g class="{c}">{txt(xk + w / 2, 123, "–" if P[k] is None else ("yes" if MASK[k] else "no"), "pt", "middle", 12, 700)}</g>')
    if MASK[k]:
        p.append(f'<g class="p-teal">{txt(xk + w / 2, 161, f3(loss[k]), "pt", "middle", 13, 700)}</g>')
xr = xs[6]
p.append(f'<g class="p-teal">{line(xr, 176, xs[8] + ws[8], 176, "stroke:var(--pc);stroke-width:1.6")}'
         f'{txt((xr + xs[8] + ws[8]) / 2, 196, f"mean over the answer: {S["resp_mean"]:.3f}", "pt", "middle", 13, 700)}</g>')
p.append(f'<g class="p-slate">{line(xs[0], 176, xs[5] + ws[5], 176, "stroke:var(--pc);stroke-width:1.6")}'
         f'{txt((xs[0] + xs[5] + ws[5]) / 2, 196, "the prompt: read, not learned", "pt", "middle", 13, 700)}</g>')
svg["sft"] = "".join(p)

# ---------------------------------------------------------------- memory
p = []
bars = [("Full fine-tuning", "16 bytes per weight", Mm["full70_GB"], "p-rose"),
        ("LoRA", "frozen weights in bf16", Mm["lora70_GB"], "p-gold"),
        ("QLoRA", "frozen weights in 4 bits", Mm["qlora70_GB"], "p-teal")]
X0, WMAX = 190, 440
sc = WMAX / Mm["full70_GB"]
for k, (t, s, v, c) in enumerate(bars):
    y = 40 + 54 * k
    p.append(txt(X0 - 10, y + 15, t, "ink", "end", 13, 700)); p.append(txt(X0 - 10, y + 31, s, "sm", "end"))
    p.append(f'<g class="{c}"><rect class="pd" x="{X0}" y="{y}" width="{v * sc:.1f}" height="30" rx="3"/>'
             f'{txt(max(X0 + v * sc, X0 + 80 * sc) + 8, y + 20, f"{v:,.0f} GB", "pt", "start", 13, 700)}</g>')
xg = X0 + 80 * sc
p.append(f'<g class="p-blue">{line(xg, 30, xg, 206, "stroke:var(--pc);stroke-width:1.6;stroke-dasharray:5 4")}'
         f'{txt(xg + 6, 214, "one 80 GB GPU", "pt", "start", 12, 700)}</g>')
p.append(txt(X0, 18, "a 70-billion-parameter model: weights, gradients and Adam state (activations not included)", "sm"))
svg["mem"] = "".join(p)

# ---------------------------------------------------------------- LoRA diagram
p = []
p.append(box(16, 64, 26, 100, "p-blue", "", rx=4)); p.append(txt(29, 56, "x", "h", "middle", 15)); p.append(txt(29, 180, "d", "sm", "middle"))
p.append(box(110, 14, 100, 100, "p-slate", "W", "d × d", fs=18))
p.append(txt(160, 128, "frozen", "sm", "middle"))
p.append(box(110, 168, 100, 20, "p-teal", "A", rx=3, fs=13)); p.append(txt(160, 204, "r × d, random start", "sm", "middle"))
p.append(box(270, 128, 20, 100, "p-orange", "B", rx=3, fs=13)); p.append(txt(300, 244, "d × r, starts at 0", "sm", "middle"))
p.append(arrow(42, 100, 108, 64)); p.append(arrow(42, 128, 108, 178))
p.append(arrow(210, 178, 268, 178))
p.append(arrow(210, 64, 352, 112)); p.append(arrow(290, 178, 352, 128))
p.append(f'<g class="p-purple"><circle class="pf" cx="362" cy="120" r="11"/>{txt(362, 125, "+", "pt h", "middle", 16)}</g>')
p.append(txt(330, 168, "× α/r", "sm", "middle"))
p.append(arrow(373, 120, 408, 120)); p.append(box(410, 70, 26, 100, "p-purple", "", rx=4)); p.append(txt(423, 62, "h", "h", "middle", 15))
lr_ = Lo["layer"]
for k, (s, cls) in enumerate([("trained: only A and B", "ink"), ("2 · d · r numbers instead of d²", "sm"),
                              (f"d = 4,096, r = 8:", "ink"), (f"{lr_['lora']:,} instead of {lr_['full']:,}", "sm"),
                              (f"{lr_['ratio']:.0f} times fewer", "sm")]):
    p.append(txt(462, 40 + 26 * k if k < 2 else 70 + 26 * k, s, cls, "start", 13 if cls == "ink" else 12, 600 if cls == "ink" else None))
svg["lora"] = "".join(p)

# ---------------------------------------------------------------- RLHF in three steps
p = []
steps = [("p-teal", "1 · Demonstrations", ["a prompt", "a person writes a good answer", "fine-tune: the SFT model"]),
         ("p-purple", "2 · Comparisons", ["SFT model: several answers", "a person ranks them", "train a reward model r(x, y)"]),
         ("p-orange", "3 · Reinforcement learning", ["the policy answers new prompts", "the reward model scores them", "PPO update, − β · KL to SFT"])]
for k, (c, t, ls) in enumerate(steps):
    x = 8 + 240 * k
    p.append(f'<g class="{c}">{txt(x + 112, 20, t, "pt", "middle", 14, 700)}</g>')
    for j, l in enumerate(ls):
        y = 34 + 66 * j
        p.append(box(x, y, 224, 44, c if j == 2 else "p-slate", l, txt="h" if j == 2 else "", fs=12.5))
        if j < 2:
            p.append(arrow(x + 112, y + 45, x + 112, y + 64))
    if k < 2:
        p.append(arrow(x + 225, 188, x + 246, 188, c, 2.2))
svg["rlhf"] = "".join(p)
SIZES["rlhf"] = (720, 216)

# ---------------------------------------------------------------- Bradley-Terry curve
p = []
X = lambda z: 90 + 540 * (z + 4) / 8
Y = lambda v: 170 - 140 * v
for v in (0, 0.5, 1):
    p.append(line(90, Y(v), 630, Y(v), "stroke:var(--line);stroke-width:1")); p.append(txt(82, Y(v) + 4, f"{v:g}", "sm", "end"))
for z in range(-4, 5, 2):
    p.append(txt(X(z), 188, f"{z}", "sm", "middle"))
p.append(txt(360, 206, "score difference r(chosen) − r(rejected)", "sm", "middle"))
p.append(txt(14, 100, "P(chosen wins)", "sm", "middle").replace("<text", '<text transform="rotate(-90 14 100)"'))
p.append(path([(X(z), Y(sig(z))) for z in np.linspace(-4, 4, 161)], "p-blue"))
for z, c, lab in ((0.8, "p-teal", f"σ(0.8) = {B['p']:.3f}, loss {B['loss']:.3f}"), (-0.8, "p-rose", f"σ(−0.8) = {B['p_rev']:.3f}, loss {B['loss_rev']:.3f}")):
    p.append(f'<g class="{c}"><circle class="pd" cx="{X(z):.1f}" cy="{Y(sig(z)):.1f}" r="5"/>'
             f'{txt(X(z) + (12 if z > 0 else -12), Y(sig(z)) + (16 if z > 0 else -8), lab, "pt", "start" if z > 0 else "end", 12, 700)}</g>')
svg["rm"] = "".join(p)

# ---------------------------------------------------------------- reward hacking: the toy as a function of KL
p = []
sel = G[(G[:, 3] <= 3.0)]
for k, (col, lab, c, lo, hi, ticks) in enumerate([(1, "reward-model score", "p-orange", 0.0, 2.4, (0, 1, 2)),
                                                   (2, "true quality", "p-green", 0.3, 0.8, (0.4, 0.6, 0.8))]):
    ox = 60 + 340 * k
    Xk = lambda v: ox + 270 * v / 3.0
    Yk = lambda v: 190 - 150 * (v - lo) / (hi - lo)
    for t in ticks:
        p.append(line(ox, Yk(t), ox + 270, Yk(t), "stroke:var(--line);stroke-width:1")); p.append(txt(ox - 6, Yk(t) + 4, f"{t:g}", "sm", "end"))
    for t in (0, 1, 2, 3):
        p.append(txt(Xk(t), 208, f"{t}", "sm", "middle"))
    p.append(txt(ox + 135, 226, "KL from the reference model (nats)", "sm", "middle"))
    p.append(f'<g class="{c}">{txt(ox + 135, 20, lab, "pt", "middle", 13, 700)}</g>')
    p.append(path([(Xk(r_[3]), Yk(r_[col])) for r_ in sel[::-1]], c, dash=None if k == 0 else "6 3"))
    if k == 1:
        p.append(f'<g class="p-green"><circle class="pd" cx="{Xk(Wg["best_kl"]):.1f}" cy="{Yk(Wg["best_q"]):.1f}" r="5"/>'
                 f'{txt(Xk(Wg["best_kl"]) + 8, Yk(Wg["best_q"]) - 8, f"best: {Wg['best_q']:.2f}", "pt", "start", 12, 700)}</g>')
p.append(txt(712, 246, "toy example: the five answers of the KL-penalty simulation", "sm", "end"))
svg["hack"] = "".join(p)
SIZES["hack"] = (720, 252)

# ---------------------------------------------------------------- RLHF vs DPO
p = []
p.append(txt(8, 52, "RLHF", "ink", "start", 15, 700)); p.append(txt(8, 152, "DPO", "ink", "start", 15, 700))
for k, (t, s, c) in enumerate([("Preference pairs", "x, chosen, rejected", "p-slate"), ("Reward model", "fit Bradley–Terry", "p-purple"),
                               ("PPO", "sample, score, update", "p-orange"), ("Policy", "", "p-teal")]):
    x = 70 + 166 * k
    p.append(box(x, 26, 140 if k < 3 else 100, 52, c, t, s or None, fs=13))
    if k < 3:
        p.append(arrow(x + 141, 52, x + 164, 52))
p.append(box(70, 126, 140, 52, "p-slate", "Preference pairs", "x, chosen, rejected", fs=13))
p.append(arrow(211, 152, 234, 152))
p.append(box(236, 126, 306, 52, "p-gold", "One loss on the policy itself", "a logistic loss on log-probability ratios", fs=13))
p.append(arrow(543, 152, 566, 152))
p.append(box(568, 126, 100, 52, "p-teal", "Policy", fs=13))
p.append(txt(70, 206, "Same optimum, π ∝ π_ref · e^(r/β): DPO needs no separate reward model and no sampling during training.", "sm"))
svg["dpo"] = "".join(p)

# ---------------------------------------------------------------- distillation bars
p = []
CL = ["Science", "Art", "Sports"]
series = [("teacher, T = 1", Ds["pT1"], "p-slate"), ("teacher, T = 2", Ds["pT"], "p-purple"), ("student, T = 2", Ds["pS"], "p-teal")]
Yd = lambda v: 190 - 160 * v
for v in (0, 0.5, 1):
    p.append(line(60, Yd(v), 700, Yd(v), "stroke:var(--line);stroke-width:1")); p.append(txt(52, Yd(v) + 4, f"{v:g}", "sm", "end"))
for i, cname in enumerate(CL):
    gx = 90 + 210 * i
    p.append(txt(gx + 84, 210, cname, "ink", "middle", 13, 700))
    for j, (lab, vals, c) in enumerate(series):
        v = vals[i]; x = gx + 56 * j
        p.append(f'<g class="{c}"><rect class="pd" x="{x}" y="{Yd(v):.1f}" width="48" height="{190 - Yd(v):.1f}" rx="2"/>'
                 f'{txt(x + 24, Yd(v) - 5, f"{v:.3f}".lstrip("0"), "pt", "middle", 12, 700)}</g>')
for j, (lab, vals, c) in enumerate(series):
    p.append(f'<g class="{c}"><rect class="pd" x="{318 + 118 * j}" y="10" width="10" height="10"/>{txt(332 + 118 * j, 19, lab, "pt", "start", 11.5, 700)}</g>')
svg["distill"] = "".join(p)
SIZES["distill"] = (720, 222)

# ---------------------------------------------------------------- teacher and student: where each part of the loss comes from
p = []
def bars(x0, base, vals, cls, title, scale=44):
    s = [txt(x0 + 42, base - scale - 10, title, "sm", "middle"),
         line(x0 - 4, base, x0 + 88, base, "stroke:var(--line);stroke-width:1")]
    for k, v in enumerate(vals):
        bx, lab = x0 + 30 * k, f"{v:.2f}".lstrip("0")
        s.append(f'<g class="{cls}"><rect class="pd" x="{bx}" y="{base - scale * v:.1f}" width="24" height="{scale * v:.1f}" rx="2"/>'
                 f'{txt(bx + 12, round(base - scale * v - 3, 1), lab, "pt sm", "middle")}</g>')
    return "".join(s)
p.append(box(8, 100, 100, 60, "p-slate", "input x", "an article", fs=13.5))
p.append(box(140, 18, 124, 56, "p-purple", "Teacher", "large, frozen", fs=14))
p.append(box(140, 186, 124, 56, "p-teal", "Student", "small, trained", fs=14))
p.append(arrow(108, 118, 139, 52)); p.append(arrow(108, 142, 139, 208))
p.append(bars(300, 80, pT, "p-purple", "teacher at T = 2"))       # unrounded, so two decimals are rounded once
p.append(bars(300, 160, pS, "p-teal", "student at T = 2"))
p.append(bars(300, 254, pS1, "p-teal", "student at T = 1"))
p.append(arrow(264, 46, 292, 58, "p-purple")); p.append(arrow(264, 196, 292, 146, "p-teal")); p.append(arrow(264, 230, 292, 238, "p-teal"))
p.append(box(470, 62, 130, 66, "p-orange", "KL divergence", "teacher ‖ student", fs=13.5, sub2="weight a T²"))
p.append(arrow(394, 60, 469, 84, "p-orange")); p.append(arrow(394, 140, 469, 108, "p-orange"))
p.append(box(480, 150, 110, 26, "p-slate", "label: science", rx=13, txt="", fs=12))
p.append(box(470, 196, 130, 66, "p-blue", "cross-entropy", "with the label", fs=13.5, sub2="weight 1 − a"))
p.append(arrow(535, 177, 535, 195)); p.append(arrow(394, 236, 469, 232, "p-blue"))
p.append(box(630, 112, 82, 70, "p-gold", "loss 𝓛", "the sum", fs=14))
p.append(arrow(600, 100, 629, 128, "p-gold")); p.append(arrow(600, 222, 629, 168, "p-gold"))
p.append(path([(671, 183), (671, 276), (202, 276), (202, 250)], "p-teal", 1.8, "5 4"))
p.append('<g class="p-teal"><path class="pd" d="M202.0,243.0 L198.5,251.0 L205.5,251.0 Z"/></g>')
p.append(f'<g class="p-teal">{txt(330, 270, "the gradient changes only the student", "pt sm", "middle", weight=600)}</g>')
svg["ts"] = "".join(p)
SIZES["ts"] = (720, 284)

# ---------------------------------------------------------------- three kinds of training data
p = []
assert 17 * 23 == 391
kinds = [(8, "p-teal", "Supervised fine-tuning", "data: a prompt and a good answer", "Explain gravity to a child.",
          "learns a mapping", "the SFT loss on the answer"),
         (244, "p-purple", "Preference pairs", "data: a prompt, chosen, rejected", "Explain gravity to a child.",
          "learns a difference", "DPO, or a reward model for RLHF"),
         (480, "p-orange", "RL with a grader", "data: prompts and a scorer", "What is 17 × 23?",
          "learns from a score", "RLVR: PPO or GRPO")]
for x, c, t, sub, prompt, learns, how in kinds:
    p.append(f'<g class="{c}">{txt(x + 112, 18, t, "pt", "middle", 14, 700)}</g>')
    p.append(txt(x + 112, 35, sub, "sm", "middle"))
    p.append(box(x, 46, 224, 36, "p-slate", f"prompt: {prompt}", txt="", fs=12.5))
    p.append(arrow(x + 112, 83, x + 112, 102))
    p.append(f'<g class="{c}">{txt(x + 112, 188, learns, "pt", "middle", 14, 700)}</g>')
    p.append(txt(x + 112, 206, how, "sm", "middle"))
p.append(box(8, 104, 224, 62, "p-teal", "a good answer", "“Everything pulls on everything;", sub2="Earth pulls on you hardest.”", fs=13))
p.append(box(244, 104, 108, 62, "p-green", "chosen", "“Things pull on", sub2="each other …”", fs=13))
p.append(box(360, 104, 108, 62, "p-rose", "rejected", "“F = G m₁m₂ / r²”", sub2="(too technical)", fs=13))
p.append(box(480, 104, 92, 62, "p-slate", "answer", "“391”", fs=13))
p.append(arrow(573, 135, 592, 135))
p.append(box(594, 104, 110, 62, "p-orange", "grader", "17 × 23 = 391?", sub2="correct: reward 1", fs=13))
svg["kinds"] = "".join(p)
SIZES["kinds"] = (720, 216)

# ---------------------------------------------------------------- the LoRA family, a timeline (arXiv years)
p = []
fam = [("LoRA", "2021", "Hu et al.", ["trains B A beside", "a frozen W"], "p-teal"),
       ("AdaLoRA", "2023", "Zhang et al.", ["its own rank for", "each matrix, set", "by importance"], "p-blue"),
       ("QLoRA", "2023", "Dettmers et al.", ["LoRA on frozen", "weights stored in", "4 bits (NF4)"], "p-gold"),
       ("VeRA", "2023", "Kopiczko et al.", ["frozen random A, B", "shared by layers;", "trains scalings"], "p-purple"),
       ("LoRA+", "2024", "Hayou et al.", ["a larger learning", "rate for B", "than for A"], "p-green"),
       ("DoRA", "2024", "Liu et al.", ["splits W into", "magnitude and", "direction"], "p-rose")]
p.append(line(20, 118, 700, 118, "stroke:var(--ink-2);stroke-width:2"))
for k, (name, yr, who, ls, c) in enumerate(fam):
    cx = 66 + 117.6 * k
    p.append(f'<g class="{c}"><rect class="pf" x="{cx - 55:.1f}" y="8" width="110" height="88" rx="8"/>'
             f'{txt(f"{cx:.1f}", 30, name, "pt h", "middle", 15, 700)}'
             + "".join(txt(f"{cx:.1f}", 50 + 15 * j, l, "sm", "middle") for j, l in enumerate(ls))
             + f'<line class="ps" x1="{cx:.1f}" y1="96" x2="{cx:.1f}" y2="112" style="stroke-width:1.6"/>'
             f'<circle class="pd" cx="{cx:.1f}" cy="118" r="6"/></g>')
    p.append(txt(f"{cx:.1f}", 142, yr, "ink", "middle", 13, 700))
    p.append(txt(f"{cx:.1f}", 158, who, "sm", "middle"))
svg["qlora"] = "".join(p)
SIZES["qlora"] = (720, 166)

# ---------------------------------------------------------------- RLAIF against RLHF (after Lee et al., 2024, Figure 2)
p = []
p.append(box(8, 66, 112, 64, "p-teal", "SFT model", "samples two", sub2="answers", fs=13.5))
rows = [(14, "p-purple", "AI rater", "a model + principles", "from the AI", "RLAIF"),
        (132, "p-blue", "Human rater", "people", "from people", "RLHF")]
for y, c, rater, rs, ps, pol in rows:
    p.append(arrow(121, 98, 146, y + 25))
    p.append(box(148, y, 126, 50, c, rater, rs, fs=13.5))
    p.append(arrow(275, y + 25, 294, y + 25))
    p.append(box(296, y, 106, 50, c, "preferences", ps, fs=13.5))
    p.append(arrow(403, y + 25, 422, y + 25))
    p.append(box(424, y, 104, 50, "p-slate", "reward model", txt="", fs=13))
    p.append(arrow(529, y + 25, 548, y + 25))
    p.append(box(550, y, 64, 50, "p-orange", "RL", "PPO", fs=13.5))
    p.append(arrow(615, y + 25, 634, y + 25))
    p.append(box(636, y, 78, 50, c, pol, "policy", fs=13.5))
p.append(txt(431, 108, "same pipeline: only the labeler changes", "sm", "middle"))
svg["rlaif"] = "".join(p)
SIZES["rlaif"] = (720, 190)

# ---------------------------------------------------------------- the text must hold these numbers; paste
if not os.path.exists(HTML):
    print("no HTML yet"); raise SystemExit
html = open(HTML).read()
fl = [x[1] for x in Wg["lora"]]
need = [
    f"0.357", f"0.223", f"0.511", f"{S['resp_sum']:.3f} / 3 = {S['resp_mean']:.3f}", f"{S['all_sum']:.3f} / 8 = {S['all_mean']:.3f}",
    f"{100 * S['prompt_share']:.0f} %", f"\\(-\\ln 0.002 = {-math.log(0.002):.3f}\\)",
    f"{Mm['full70_GB']:,.0f} GB", f"{Mm['gpus80']:.0f} GPUs", f"{Mm['full7_GB']:.0f} GB", f"{Mm['lora70_GB']:.0f} GB", f"{Mm['qlora70_GB']:.0f} GB",
    f"{Mm['qlora65_GB']:.1f} GB", f"{Lo['layer']['lora']:,}", f"{Lo['layer']['full']:,}", f"{Lo['layer']['ratio']:.0f} times",
    f"{Lo['model7']:,}", f"{Lo['model7_pct']:.2f} %", f"{Lo['gpt3']:,}", f"{Lo['gpt3_MB']:.1f} MB", f"{Lo['gpt3_ratio']:,.0f}",
    f"\\sigma(0.8) = {B['p']:.3f}", f"-\\ln {B['p']:.3f} = {B['loss']:.3f}", f"{B['loss_rev']:.3f}",
    f"{Dp['uw']:.1f}", f"\\beta (2.0 - (-2.0)) = {Dp['margin']:.1f}", f"\\sigma(0.4) = {Dp['sig']:.3f}", f"{Dp['loss']:.3f}",
    f"\\ln 2 = {Dp['start']:.3f}", f"{Dp['weight']:.3f}",
    f"[{', '.join(f'{v:.3f}' for v in Ds['pT'])}]", f"[{', '.join(f'{v:.3f}' for v in Ds['pS'])}]", f"{Ds['KL']:.4f}",
    f"{Ds['term']:.4f}", f"{Ds['L']:.3f}", f"{Ds['CE']:.3f}", f"{Ds['ceterm']:.3f}",
    f"[{', '.join(f'{v:.3f}' for v in Ds['pS1'])}]",
    f"{100 * Wg['forget_lr1'][0][0]:.0f} %", f"{100 * Wg['forget_lr1'][1][0]:.0f} %", f"{100 * Wg['forget_lr1'][1][1]:.0f} %",
    f"{100 * Wg['forget_lr1_mix20'][1][0]:.0f} %", f"{100 * Wg['forget_lr1_mix20'][1][1]:.0f} %",
    f"{100 * fl[0]:.0f} %", f"{100 * fl[1]:.0f} %", f"{100 * fl[2]:.0f} %",
    f"{out['flow']['state_MB']:.1f} MB", f"{out['flow']['lora_mem_GB']:.1f} GB", f"{out['flow']['lora_file_MB']:.1f} MB", "17 \\times 23 = 391",
    f"{Wg['beta']['0.05']['q']:.2f}", f"{Wg['beta']['20']['q']:.2f}", f"{Wg['best_q']:.2f}", f"{Wg['beta']['0.05']['p'][4] * 100:.0f} %",
]
missing = [n for n in need if n not in html]
if missing:
    print("NOT IN THE TEXT:", missing)
for key, body in svg.items():
    uid = f'data-id="c11-s08-{key}"'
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
