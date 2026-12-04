"""Section 11.10 (efficient inference): every number used in the section and its figures.
   Writes fig1110.json and pastes the figures into site/lectures/ch11/10-efficient-inference.html:
     mem      weights at 32, 16, 8 and 4 bits for the three model shapes; KV cache per token and at 8 192 tokens
     bound    tokens per second bound = bandwidth / bytes read per token, for the worked example
     kv       token positions computed with and without a KV cache (prompt p, s decoding steps)
     quant    the 8-weight worked example (4 bits, one scale) and the 96 widget weights with and without the outlier
     online   online softmax over two tiles equals the softmax
     toy      quality against bits on a toy linear layer (relative output error), per tensor and per group
     batch    tokens per second per sequence and in total against the batch size (memory-bound only)
     long     KV cache of one sequence against context length, and where it equals the weights
     widgets  W.c11lib10 in site/js/widgets-ch11j.js, run with node, must agree with the numbers above
     svg      the figures (phases, gqa, paged, toy, flash, long, batch, chart)
       cd tools/figures && uv run --with numpy python fig1110.py"""
import json
import math
import os
import re
import subprocess
import numpy as np

SIZES = {}
HTML = "../../site/lectures/ch11/10-efficient-inference.html"
out = {}
GB = 1e9

# ---------------------------------------------------------------- the widget library, run with node
js = subprocess.run(["node", "-e", """
require('../../site/js/widgets-ch11j.js'); const L = Widgets.c11lib10;
const q = {}; [false, true].forEach(o => [8, 4, 3, 2].forEach(b => [96, 32, 8].forEach(g => {
  const w = o ? L.withOutlier() : L.WEIGHTS, r = L.quantize(w, b, g); q[`${o ? 1 : 0}-${b}-${g}`] = r.deq; })));
console.log(JSON.stringify({MODELS: L.MODELS, DEVICES: L.DEVICES, W: L.WEIGHTS, OUT: L.OUT, OUTV: L.OUTV, q,
  kv: L.MODELS.map(m => L.kvPerToken(m)), work: [L.kvWork(4, 4), L.kvWork(1000, 1000)]}));"""], capture_output=True, text=True, check=True)
J = json.loads(js.stdout)
M = {m["key"]: m for m in J["MODELS"]}
D = {d["key"]: d for d in J["DEVICES"]}

# ---------------------------------------------------------------- memory of weights and KV cache
kvpt = lambda m, bits=16: 2 * m["L"] * m["kv"] * m["dh"] * bits / 8
for m, k in zip(J["MODELS"], J["kv"]):
    assert kvpt(m) == k
out["mem"] = {m["key"]: {"P": m["P"], **{f"w{b}": m["P"] * b / 8 / GB for b in (32, 16, 8, 4)},
                         "kv_tok": kvpt(m), "kv_8k": kvpt(m) * 8192 / GB, "kv_mha_tok": 2 * m["L"] * m["h"] * m["dh"] * 2}
              for m in J["MODELS"]}
m8 = M["8b"]
out["kv8"] = {"tok": kvpt(m8), "tok_kB": kvpt(m8) / 1e3, "ctx8k_GB": kvpt(m8) * 8192 / GB,
              "mha_ratio": m8["h"] / m8["kv"], "mha_8k_GB": 2 * m8["L"] * m8["h"] * m8["dh"] * 2 * 8192 / GB}

# ---------------------------------------------------------------- the speed bound (one sequence, short context)
w16, w4 = m8["P"] * 2, m8["P"] * 0.5
out["bound"] = {"w16": w16 / GB, "w4": w4 / GB,
                "t_4090_16": D["4090"]["bw"] * GB / w16, "t_lap_16": D["lap"]["bw"] * GB / w16, "t_lap_4": D["lap"]["bw"] * GB / w4,
                "t_h100_16": D["h100"]["bw"] * GB / w16}

# ---------------------------------------------------------------- KV cache work
def work(p, s):
    wo = p + sum(p + k for k in range(1, s + 1))
    return {"without": wo, "with": p + s}
assert work(4, 4) == J["work"][0] and work(1000, 1000) == J["work"][1]
out["work"] = {"small": work(4, 4), "big": work(1000, 1000)}

# ---------------------------------------------------------------- quantization
def quant(w, bits, g=None):
    w = np.asarray(w, float); g = g or len(w); qmax = 2 ** (bits - 1) - 1
    q = np.zeros(len(w), int); deq = np.zeros(len(w)); sc = []
    for a in range(0, len(w), g):
        part = w[a:a + g]; s = np.abs(part).max() / qmax; sc.append(s)
        x = part / s
        assert np.all(np.abs(np.abs(x - np.floor(x)) - 0.5) > 1e-9), "a tie: pick other numbers"
        q[a:a + g] = np.clip(np.round(x), -qmax, qmax); deq[a:a + g] = s * q[a:a + g]
    return q, deq, sc
EX = [0.42, -1.27, 0.08, 2.10, -0.55, 0.91, -0.19, 1.63]
q, deq, sc = quant(EX, 4)
out["qex"] = {"w": EX, "s": sc[0], "q": q.tolist(), "deq": deq.round(3).tolist(), "err": (np.asarray(EX) - deq).round(3).tolist(),
              "maxerr": float(np.abs(np.asarray(EX) - deq).max()), "half": sc[0] / 2,
              "bytes16": 2 * len(EX), "bytes4": len(EX) * 4 / 8 + 2}
Wt = np.array(J["W"]); Wo = Wt.copy(); Wo[J["OUT"]] = J["OUTV"]
qq = {}
for o, w in ((0, Wt), (1, Wo)):
    idx = [i for i in range(len(w)) if not (o and i == J["OUT"])]
    for b in (8, 4, 3, 2):
        for g in (96, 32, 8):
            qi, dq, _ = quant(w, b, g)
            assert np.allclose(dq, J["q"][f"{o}-{b}-{g}"], atol=1e-12)
            qq[f"{o}-{b}-{g}"] = {"zeros": int(sum(qi[i] == 0 for i in idx)), "rmse": float(np.sqrt(np.mean((w[idx] - dq[idx]) ** 2)))}
out["quant"] = qq
out["quant_s_out"] = J["OUTV"] / 7

# ---------------------------------------------------------------- online softmax over two tiles
z = np.array([2.0, 0.5, 3.0, 1.0, 4.0, 0.0])
t1, t2 = z[:3], z[3:]
m1 = t1.max(); l1 = np.exp(t1 - m1).sum()
m2 = max(m1, t2.max()); l2 = l1 * np.exp(m1 - m2) + np.exp(t2 - m2).sum()
full = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
assert np.allclose(np.exp(z - m2) / l2, full)
out["online"] = {"z": z.tolist(), "m1": m1, "l1": l1, "m2": m2, "l2": l2, "corr": float(np.exp(m1 - m2)), "p": full.round(3).tolist()}

# ---------------------------------------------------------------- toy: a linear layer's output error against bits
rs = np.random.default_rng(3)
Wl = rs.standard_normal((128, 128))
Wl_out = Wl.copy(); Wl_out[rs.integers(0, 128, 6), rs.integers(0, 128, 6)] = 20.0      # six outlier weights
X = rs.standard_normal((128, 200))
def rel(Wm, bits, g):
    dq = np.vstack([quant(r, bits, g)[1] for r in Wm])                                  # quantize each output row
    return float(np.linalg.norm(Wm @ X - dq @ X) / np.linalg.norm(Wm @ X))
BB = [8, 6, 5, 4, 3, 2]
out["toy"] = {"bits": BB,
              "plain_row": [rel(Wl, b, 128) for b in BB],
              "out_row": [rel(Wl_out, b, 128) for b in BB],
              "out_g32": [rel(Wl_out, b, 32) for b in BB]}

# ---------------------------------------------------------------- batching (memory-bound only) and long context
h = D["h100"]; ctx = 4096
kv_seq = kvpt(m8) * ctx
Bs = [1, 2, 4, 8, 16, 32, 64]
out["batch"] = {"ctx": ctx, "kv_seq": kv_seq / GB, "B": Bs,
                "per": [h["bw"] * GB / (w16 + b * kv_seq) for b in Bs], "tot": [b * h["bw"] * GB / (w16 + b * kv_seq) for b in Bs],
                "Bmax": int((h["mem"] * GB - w16) // kv_seq)}
CT = [1024, 4096, 8192, 16384, 32768, 65536, 131072]
out["long"] = {"ctx": CT, "kv": [kvpt(m8) * c / GB for c in CT], "cross": w16 / kvpt(m8), "kv128k": kvpt(m8) * 131072 / GB,
               "scores_1k": 1024 ** 2, "scores_128k": 131072 ** 2}
json.dump(out, open("fig1110.json", "w"), indent=1)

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
def line(x1, y1, x2, y2, st="stroke:var(--ink-2);stroke-width:1"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
def path(pts, cls, w=2.6, dash=None):
    d = "".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    st = f"stroke-width:{w}" + (f";stroke-dasharray:{dash}" if dash else "")
    return f'<g class="{cls}"><path class="ps" d="{d}" style="{st}"/></g>'
def dots(pts, cls, r=3.4):
    return "".join(f'<g class="{cls}"><circle class="pd" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/></g>' for x, y in pts)
def rect(x, y, w, hgt, cls, kind="pf", rx=3, extra=""):
    return f'<g class="{cls}"><rect class="{kind}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{hgt:.1f}" rx="{rx}"{extra}/></g>'
def fmt(v):
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")

svg = {}

# ---------------------------------------------------------------- phases: prefill and decode on a time line
p = []
p.append(box(10, 30, 150, 64, "p-slate", "Prompt", "all its tokens at once", fs=14))
p.append(arrow(162, 62, 196, 62))
p.append(box(198, 30, 170, 64, "p-blue", "Prefill", "one pass over the prompt", fs=14, sub2="many tokens: compute-bound"))
p.append(arrow(370, 62, 404, 62))
for k in range(6):
    p.append(box(406 + k * 50, 30, 44, 64, "p-orange", f"tok {k + 1}", fs=11))
p.append(ptxt("p-orange", 556, 112, "Decode: one pass per new token", "pt", "middle", 12.5, 700))
p.append(ptxt("p-orange", 556, 128, "each reads all the weights: memory-bound", "pt", "middle", 12.5, 700))
Y0 = 150
p.append(line(10, Y0, 700, Y0, "stroke:var(--ink-2);stroke-width:1.4"))
p.append(arrow(690, Y0, 712, Y0, "p-slate"))
p.append(txt(712, Y0 + 18, "time", "sm", "end"))
p.append(f'<g class="p-teal"><path class="ps" d="M10,{Y0 - 8} L10,{Y0 + 8} M404,{Y0 - 8} L404,{Y0 + 8}" style="stroke-width:2"/></g>')
p.append(arrow(14, Y0 + 26, 400, Y0 + 26, "p-teal", 2))
p.append(arrow(400, Y0 + 26, 14, Y0 + 26, "p-teal", 2))
p.append(ptxt("p-teal", 207, Y0 + 46, "time to first token: grows with the prompt", "pt", "middle", 12.5, 700))
p.append(f'<g class="p-purple"><path class="ps" d="M406,{Y0 - 8} L406,{Y0 + 8} M456,{Y0 - 8} L456,{Y0 + 8}" style="stroke-width:2"/></g>')
p.append(arrow(408, Y0 + 26, 454, Y0 + 26, "p-purple", 2))
p.append(ptxt("p-purple", 410, Y0 + 46, "time per output token", "pt", "start", 12.5, 700))
p.append(txt(410, Y0 + 64, "tokens per second = 1 / time per token", "sm", "start"))
svg["phases"] = "".join(p); SIZES["phases"] = (720, 222)

# ---------------------------------------------------------------- gqa: multi-head, grouped-query and multi-query attention
p = []
cols = [("Multi-head (MHA)", 8, "p-rose"), ("Grouped-query (GQA)", 2, "p-teal"), ("Multi-query (MQA)", 1, "p-green")]
for c, (title, g, cls) in enumerate(cols):
    x0 = 10 + c * 240
    p.append(ptxt(cls, x0 + 110, 20, title, "pt", "middle", 14, 700))
    for i in range(8):
        x = x0 + 8 + i * 26
        p.append(rect(x, 34, 20, 26, "p-blue", "pd", 3))
        grp = i * g // 8
        kx = x0 + 8 + (grp * 8 // g) * 26 + (8 // g - 1) * 13
        p.append(line(x + 10, 61, kx + 10, 96, "stroke:var(--line);stroke-width:1.2"))
    for j in range(g):
        kx = x0 + 8 + (j * 8 // g) * 26 + (8 // g - 1) * 13
        p.append(rect(kx, 98, 20, 26, cls, "pd", 3))
        p.append(rect(kx, 128, 20, 26, cls, "pf", 3))
    p.append(txt(x0 + 110, 176, f"{8} query heads, {g} key-value head{'s' if g > 1 else ''}", "sm", "middle"))
    p.append(ptxt(cls, x0 + 110, 196, f"KV cache: {g}/8 of multi-head", "pt", "middle", 13, 700))
p.append(txt(4, 52, "Q", "sm", "start", 12, 700)); p.append(txt(4, 116, "K", "sm", "start", 12, 700)); p.append(txt(4, 146, "V", "sm", "start", 12, 700))
svg["gqa"] = "".join(p); SIZES["gqa"] = (720, 206)

# ---------------------------------------------------------------- paged: KV cache in fixed-size blocks
p = []
p.append(ptxt("p-slate", 10, 18, "Reserved per sequence", "pt", "start", 13.5, 700))
p.append(txt(10, 34, "room for the longest possible answer, mostly empty", "sm"))
for r_, (cls, used) in enumerate((("p-blue", 5), ("p-orange", 2), ("p-purple", 7))):
    y = 46 + r_ * 34
    for k in range(10):
        p.append(rect(10 + k * 30, y, 26, 26, cls, "pd" if k < used else "pf", 3, ' style="opacity:%s"' % ("1" if k < used else ".45")))
p.append(txt(160, 172, "14 of 30 slots used: memory sits idle", "sm", "middle"))
p.append(arrow(330, 96, 380, 96, "p-slate", 2))
p.append(ptxt("p-teal", 392, 18, "Paged (vLLM)", "pt", "start", 13.5, 700))
p.append(txt(392, 34, "blocks of a few tokens, handed out as a sequence grows", "sm"))
order_ = ["p-blue", "p-orange", "p-blue", "p-purple", "p-purple", "p-blue", "p-purple", "p-orange", "p-purple", "p-blue",
          "p-purple", "p-purple", "p-blue", "p-purple"]
for k, cls in enumerate(order_):
    x = 392 + (k % 7) * 44; y = 46 + (k // 7) * 40
    p.append(rect(x, y, 38, 32, cls, "pd", 4))
for k in range(14, 21):
    x = 392 + (k % 7) * 44; y = 46 + (k // 7) * 40
    p.append(rect(x, y, 38, 32, "p-slate", "pf", 4, ' style="opacity:.5"'))
p.append(txt(546, 178, "same 14 blocks; the free ones serve more sequences", "sm", "middle"))
p.append(txt(546, 194, "a block table maps each sequence to its blocks", "sm", "middle"))
svg["paged"] = "".join(p); SIZES["paged"] = (720, 202)

# ---------------------------------------------------------------- toy: relative output error against bits
p = []
T = out["toy"]
Xt = lambda i: 90 + 110 * i
Yt = lambda v: 186 - 160 * min(1, math.log10(max(v, 1e-3)) / 3 + 1)
for v in (0.001, 0.01, 0.1, 1):
    p.append(line(80, Yt(v), 660, Yt(v), "stroke:var(--line);stroke-width:1")); p.append(txt(74, Yt(v) + 4, f"{v:g}", "sm", "end"))
for i, b in enumerate(T["bits"]):
    p.append(txt(Xt(i), 204, f"{b} bits", "sm", "middle"))
for key, cls, dash, lab in (("plain_row", "p-blue", None, "no outliers, one scale per row"),
                            ("out_row", "p-rose", "6 4", "six outlier weights, one scale per row"),
                            ("out_g32", "p-teal", None, "six outlier weights, one scale per 32 weights")):
    pts = [(Xt(i), Yt(v)) for i, v in enumerate(T[key])]
    p.append(path(pts, cls, 2.6, dash)); p.append(dots(pts, cls))
for k, (cls, lab) in enumerate((("p-blue", "no outliers, one scale per row"), ("p-rose", "six outlier weights, one scale per row"),
                                ("p-teal", "six outlier weights, one scale per 32 weights"))):
    p.append(ptxt(cls, 96, 18 + 16 * k, lab, "pt", "start", 12.5, 700))
p.append(txt(30, 110, "relative output error", "sm", "middle").replace("<text", '<text transform="rotate(-90 30 110)"'))
svg["toy"] = "".join(p); SIZES["toy"] = (720, 212)

# ---------------------------------------------------------------- flash: where attention's scores live
p = []
p.append(box(10, 30, 210, 130, "p-slate", "Main memory (HBM)", "high-bandwidth memory:", fs=14, sub2="large, slower; weights, KV cache"))
p.append(box(244, 46, 142, 98, "p-gold", "On-chip SRAM", "static random-access", fs=13, sub2="memory: tiny, very fast"))
p.append(ptxt("p-rose", 470, 22, "Standard attention", "pt", "start", 14, 700))
p.append(txt(470, 40, "writes all n × n scores to HBM,", "sm")); p.append(txt(470, 54, "then reads them back", "sm"))
p.append(f'<g class="p-rose"><path class="ps" d="M386,82 C424,82 440,76 466,76" style="stroke-width:2"/><path class="ps" d="M220,58 C250,16 420,14 466,60" style="stroke-width:2;stroke-dasharray:5 4"/></g>')
for i in range(5):
    for j in range(5):
        p.append(rect(470 + j * 16, 62 + i * 12, 14, 10, "p-rose", "pd" if j <= i else "pf", 1))
p.append(ptxt("p-teal", 470, 142, "FlashAttention", "pt", "start", 14, 700))
p.append(txt(470, 160, "one tile at a time, kept on chip; only the output", "sm"))
p.append(txt(470, 175, "goes back: the full score matrix is never stored", "sm"))
for j in range(3):
    p.append(rect(276 + j * 26, 154, 22, 16, "p-teal", "pd", 2))
p.append(arrow(330, 140, 330, 152, "p-teal"))
p.append(ptxt("p-teal", 360, 192, "the same result, far fewer bytes moved", "pt", "middle", 12.5, 700))
svg["flash"] = "".join(p); SIZES["flash"] = (720, 200)

# ---------------------------------------------------------------- long: KV cache against context length
p = []
Lg = out["long"]
Xl = lambda c: 80 + 600 * math.log2(c / 1024) / 7
Yl = lambda g: 176 - 150 * g / 20
for g in (0, 5, 10, 15, 20):
    p.append(line(74, Yl(g), 690, Yl(g), "stroke:var(--line);stroke-width:1")); p.append(txt(68, Yl(g) + 4, f"{g}", "sm", "end"))
for c in Lg["ctx"]:
    p.append(txt(Xl(c), 194, f"{c // 1024}k", "sm", "middle"))
pts = [(Xl(c), Yl(v)) for c, v in zip(Lg["ctx"], Lg["kv"])]
p.append(path(pts, "p-orange", 2.8)); p.append(dots(pts, "p-orange"))
p.append(f'<g class="p-blue">{line(74, Yl(out["bound"]["w16"]), 690, Yl(out["bound"]["w16"]), "stroke:var(--pc);stroke-width:2;stroke-dasharray:6 4")}</g>')
p.append(ptxt("p-blue", 84, Yl(out["bound"]["w16"]) - 6, f"the 8B model's weights in 16 bits: {out['bound']['w16']:.1f} GB", "pt", "start", 12.5, 700))
p.append(ptxt("p-orange", 84, 22, "KV cache of one sequence, 8B model (8 KV heads, 16 bits)", "pt", "start", 12.5, 700))
p.append(ptxt("p-orange", Xl(131072) - 10, Yl(Lg["kv128k"]) - 8, f"{Lg['kv128k']:.1f} GB", "pt", "end", 12, 700))
p.append(txt(30, 100, "GB", "sm", "middle"))
p.append(txt(385, 212, "context length (tokens, doubling)", "sm", "middle"))
svg["long"] = "".join(p); SIZES["long"] = (720, 218)

# ---------------------------------------------------------------- batch: tokens per second against batch size
p = []
Bt = out["batch"]
Xb = lambda i: 90 + 95 * i
Ytot = lambda v: 176 - 150 * v / 5000
Yper = lambda v: 176 - 150 * v / 250
for v in (0, 1000, 2000, 3000, 4000, 5000):
    p.append(line(80, Ytot(v), 690, Ytot(v), "stroke:var(--line);stroke-width:1"))
    p.append(ptxt("p-teal", 74, Ytot(v) + 4, f"{v:,}", "pt", "end", 11))
    p.append(ptxt("p-purple", 696, Ytot(v) + 4, f"{v * 250 // 5000}", "pt", "start", 11))
for i, b in enumerate(Bt["B"]):
    p.append(txt(Xb(i), 194, f"{b}", "sm", "middle"))
pts_t = [(Xb(i), Ytot(v)) for i, v in enumerate(Bt["tot"])]
pts_p = [(Xb(i), Yper(v)) for i, v in enumerate(Bt["per"])]
p.append(path(pts_t, "p-teal", 2.8)); p.append(dots(pts_t, "p-teal"))
p.append(path(pts_p, "p-purple", 2.8, "6 4")); p.append(dots(pts_p, "p-purple"))
p.append(ptxt("p-teal", 92, 18, "all sequences together (left axis)", "pt", "start", 12.5, 700))
p.append(ptxt("p-purple", 92, 34, "each sequence (right axis)", "pt", "start", 12.5, 700))
p.append(txt(385, 212, f"batch size: sequences decoded together (8B model, 16 bits, {Bt['ctx']:,} tokens each, H100 bandwidth)", "sm", "middle"))
svg["batch"] = "".join(p); SIZES["batch"] = (720, 218)

# ---------------------------------------------------------------- chart: which lever when
p = []
p.append(box(250, 6, 220, 40, "p-slate", "Does it fit in memory?", fs=14))
p.append(arrow(250, 26, 196, 26)); p.append(txt(222, 20, "no", "sm", "middle"))
p.append(box(6, 6, 188, 64, "p-blue", "Fewer bits", "4-bit weights, 8-bit KV cache", fs=13, sub2="or a smaller, distilled model"))
p.append(arrow(360, 47, 360, 76)); p.append(txt(372, 66, "yes", "sm"))
p.append(box(250, 78, 220, 40, "p-slate", "Fast enough for one user?", fs=14))
p.append(arrow(470, 98, 524, 98)); p.append(txt(497, 92, "no", "sm", "middle"))
p.append(box(526, 66, 188, 64, "p-orange", "Speculative decoding", "fewer bits read per token", fs=13, sub2="(quantization helps here too)"))
p.append(arrow(360, 119, 360, 148)); p.append(txt(372, 138, "yes", "sm"))
p.append(box(250, 150, 220, 40, "p-slate", "Many users at once?", fs=14))
p.append(arrow(250, 170, 196, 170)); p.append(txt(222, 164, "yes", "sm", "middle"))
p.append(box(6, 138, 188, 64, "p-teal", "Batching", "continuous batching,", fs=13, sub2="a paged KV cache (vLLM)"))
p.append(arrow(360, 191, 360, 220)); p.append(txt(372, 210, "and", "sm"))
p.append(box(250, 222, 220, 40, "p-slate", "Long prompts?", fs=14))
p.append(arrow(470, 242, 524, 242)); p.append(txt(497, 236, "yes", "sm", "middle"))
p.append(box(526, 210, 188, 64, "p-purple", "GQA models", "FlashAttention, 8-bit KV,", fs=13, sub2="prompt caching"))
svg["chart"] = "".join(p); SIZES["chart"] = (720, 280)

# ---------------------------------------------------------------- the text must hold these numbers; paste
if not os.path.exists(HTML):
    print("no HTML yet"); raise SystemExit
html = open(HTML).read()
Mm, Bd, Wk, Qx, On, Q, Bt, Lg = out["mem"], out["bound"], out["work"], out["qex"], out["online"], out["quant"], out["batch"], out["long"]
need = [
    *[fmt(Mm[k][f"w{b}"]) for k in ("1b", "8b", "70b") for b in (32, 16, 8, 4)],
    f"{out['kv8']['tok']:,.0f}", f"{out['kv8']['ctx8k_GB']:.2f} GB", f"{out['kv8']['mha_8k_GB']:.1f} GB",
    f"{Bd['t_4090_16']:.0f}", f"{Bd['t_lap_16']:.1f}", f"{Bd['t_lap_4']:.0f}",
    f"{Wk['small']['without']}", f"{Wk['big']['without']:,}", f"{Wk['big']['with']:,}",
    f"{Qx['s']:.2f}", *[str(v) for v in Qx["q"]], f"{Qx['maxerr']:.3f}",
    f"{Q['0-4-96']['zeros']} of 96", f"{Q['1-4-96']['zeros']} of the 95", f"{Q['1-4-8']['zeros']}",
    f"{On['l1']:.3f}", f"{On['l2']:.3f}", f"{On['corr']:.3f}",
    f"{Lg['cross']:,.0f}", f"{Lg['kv128k']:.1f} GB", f"{Bt['Bmax']}",
    f"{Bt['per'][0]:.0f}", f"{Bt['tot'][-1]:,.0f}", f"{Bt['per'][-1]:.0f}",
]
missing = [n_ for n_ in need if n_ not in html]
if missing:
    print("NOT IN THE TEXT:", missing)
for key, body in svg.items():
    uid = f'data-id="c11-s10-{key}"'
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
