"""Section 11.6 (encoder, decoder and encoder-decoder models): every number used in the section and its figures.
   Writes fig116.json and pastes the figures into site/lectures/ch11/06-encoder-decoder.html:
     maskex   the worked example: causal softmax of the scores [[2,1,0],[1,3,0],[0,1,2]], outputs with
              v = (1,0), (0,1), (1,1); unmasked row 1; token 3 changed to scores (0,0,4) and value (3,3)
     causal   kept scores T(T+1)/2 for T = 6
     cross    toy cross-attention weights: softmax of hand-set scores (same scores as widget c11gen)
     count    parameters of the 2017 base and big models with the counting rule of 11.5
     bleu     ratios from Table 2 of Vaswani et al.; then-and-now ratios
     svg      the figures (three, bert, mask, parallel, cross, decblock, bleu, t5, timeline)
       cd tools/figures && uv run --with numpy python fig116.py"""
import json
import math
import re
import numpy as np

HTML = "../../site/lectures/ch11/06-encoder-decoder.html"
out = {}
r = lambda a, n=3: np.round(np.asarray(a, dtype=float), n).tolist()

def softmax(S, causal=False):
    S = np.array(S, dtype=float)
    if causal:
        S = S + np.triu(np.full(S.shape, -np.inf), k=1)
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

# ---------------------------------------------------------------- worked example
S = np.array([[2, 1, 0], [1, 3, 0], [0, 1, 2]], float)
V = np.array([[1, 0], [0, 1], [1, 1]], float)
Pu = softmax(S)
Pc = softmax(S, True)
S2, V2 = S.copy(), V.copy(); S2[2] = [0, 0, 4]; V2[2] = [3, 3]
Pc2 = softmax(S2, True)
out["maskex"] = {"unmasked_row1": r(Pu[0]), "unmasked_out1": r(Pu[0] @ V), "causal": r(Pc), "out": r(Pc @ V),
                 "changed_row3": r(Pc2[2]), "changed_out3": r((Pc2 @ V2)[2]),
                 "rows12_same": bool(np.allclose((Pc2 @ V2)[:2], (Pc @ V)[:2]))}
out["causal"] = {"T": 6, "kept": 6 * 7 // 2, "all": 36, "masked": 36 - 21}

# ---------------------------------------------------------------- toy cross-attention (same as c11gen)
SRC, OUTS = ["the", "black", "cat"], ["le", "chat", "noir", "</s>"]
CROSS = [[2.2, 0.0, 0.9], [0.0, 0.4, 2.5], [-0.5, 2.6, 0.2], [0.5, 0.4, 0.9]]
Wc = softmax(CROSS)
out["cross"] = {"scores": CROSS, "weights": r(Wc, 2)}

# ---------------------------------------------------------------- parameter counts (rule of 11.5)
def counts(d, d_ff, V=37000, N=6):
    attn = 4 * d * d + 4 * d
    ffn = 2 * d * d_ff + d_ff + d
    norm = 2 * d
    enc = attn + ffn + 2 * norm
    dec = 2 * attn + ffn + 3 * norm
    stacks = N * (enc + dec)
    emb = V * d
    return dict(attn=attn, ffn=ffn, norm=norm, enc=enc, dec=dec, stacks=stacks, emb=emb, total=stacks + emb,
                dec_share=round(100 * N * dec / stacks, 1), saved=2 * emb)
base, big = counts(512, 2048), counts(1024, 4096)
out["count"] = {"base": base, "big": big}

# ---------------------------------------------------------------- Table 2 and then-and-now
T2 = [("GNMT + RL", 24.6, 2.3e19), ("ConvS2S", 25.16, 9.6e18), ("ConvS2S ensemble", 26.36, 7.7e19),
      ("Transformer base", 27.3, 3.3e18), ("Transformer big", 28.4, 2.3e19)]
out["bleu"] = {"big_minus_best": round(28.4 - 26.36, 2), "base_cost_vs_convs2s_ens_pct": round(100 * 3.3e18 / 7.7e19, 1),
               "params_ratio": round(405e9 / 213e6), "compute_ratio": round(3.8e25 / 2.3e19 / 1e6, 2)}
json.dump(out, open("fig116.json", "w"), indent=1)

# ---------------------------------------------------------------- the text must say what was computed
html = open(HTML).read()
f3 = lambda v: f"{v:.3f}"
c = lambda v: f"{v:,}".replace(",", "{,}")
need = [
    f"({f3(Pu[0][0])}, {f3(Pu[0][1])}, {f3(Pu[0][2])})", f"output \\(({f3((Pu[0] @ V)[0])}, {f3((Pu[0] @ V)[1])})\\)",
    f"\\(({f3(Pc[1][0])}, {f3(Pc[1][1])}, 0)\\)", f"({f3((Pc @ V)[2][0])}, {f3((Pc @ V)[2][1])})",
    f"({f3(Pc2[2][0])}, {f3(Pc2[2][1])}, {f3(Pc2[2][2])})", f"({f3((Pc2 @ V2)[2][0])}, {f3((Pc2 @ V2)[2][1])})",
    c(base["attn"]), c(base["ffn"]), c(base["enc"]), c(base["dec"]), c(base["stacks"]), c(base["emb"]), c(base["total"]),
    f"{base['dec_share']:.0f} %", f"{6 * base['dec']:,}", f"{base['saved']:,}", f"{base['enc']:,} parameters", f"{base['dec']:,}",
    f"{out['bleu']['big_minus_best']} points", f"{out['bleu']['base_cost_vs_convs2s_ens_pct']} %",
    c(out['bleu']['params_ratio']), "1.65 \\cdot 10^6",
]
html_big = f"{big['total'] / 1e6:.1f} million"
if "BIGCOUNT" in html:
    html = html.replace("BIGCOUNT", html_big)
need.append(html_big)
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
    ang = math.atan2(y2 - y1, x2 - x1); L = 7
    p1 = (x2 - L * math.cos(ang - 0.42), y2 - L * math.sin(ang - 0.42))
    p2 = (x2 - L * math.cos(ang + 0.42), y2 - L * math.sin(ang + 0.42))
    st = f"stroke-width:{w}" + (";stroke-dasharray:5 4" if dash else "")
    return (f'<g class="{cls}"><line class="ps" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
            f'<path class="pd" d="M{x2:.1f},{y2:.1f} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z"/></g>')
def txt(x, y, s, cls="", anchor="start", fs=None, weight=None):
    st = []
    if fs: st.append(f"font-size:{fs}px")
    if weight: st.append(f"font-weight:{weight}")
    sty = f' style="{";".join(st)}"' if st else ""
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}"{sty}>{s}</text>'
def grid(x, y, n, m, cs, ok, cls, op=0.7):
    """n rows, m columns; ok(i, j) -> allowed. Allowed cells filled, others crossed."""
    s = [f'<g class="{cls}">']
    for i in range(n):
        for j in range(m):
            X, Y = x + j * cs, y + i * cs
            if ok(i, j):
                s.append(f'<rect class="pd" x="{X + 1}" y="{Y + 1}" width="{cs - 2}" height="{cs - 2}" rx="2" style="opacity:{op}"/>')
            else:
                s.append(f'<rect x="{X + 1}" y="{Y + 1}" width="{cs - 2}" height="{cs - 2}" rx="2" style="fill:none;stroke:var(--line);stroke-width:1"/>')
    s.append('</g>')
    return "".join(s)
def cross_mark(X, Y, cs):
    k = cs * 0.3
    return (f'<g class="p-slate"><line class="ps" x1="{X + k}" y1="{Y + k}" x2="{X + cs - k}" y2="{Y + cs - k}" style="stroke-width:1.3;opacity:.6"/>'
            f'<line class="ps" x1="{X + cs - k}" y1="{Y + k}" x2="{X + k}" y2="{Y + cs - k}" style="stroke-width:1.3;opacity:.6"/></g>')

svg = {}

# ---------------------------------------------------------------- three families
p = []
PAN = [(8, "p-teal", "Encoder-only", "BERT, RoBERTa", "classify · tag · search"),
       (248, "p-blue", "Decoder-only", "GPT, LLaMA", "write · chat · code"),
       (488, "p-purple", "Encoder–decoder", "T5, BART, Whisper", "translate · summarize · transcribe")]
for k, (x0, cl, title, models, uses) in enumerate(PAN):
    cx = x0 + 112
    p.append(f'<g class="{cl}"><rect class="pf" x="{x0}" y="4" width="224" height="262" rx="12" style="opacity:.35"/></g>')
    p.append(f'<g class="{cl}">' + txt(cx, 24, title, "pt h", "middle", 15) + "</g>")
    p.append(txt(cx, 41, models, "sm", "middle"))
    if k == 0:
        for j, w in enumerate(["the", "cat", "sat", "on"]):
            xx = x0 + 22 + j * 48
            p.append(f'<g class="{cl}"><rect class="pd" x="{xx + 6}" y="52" width="28" height="16" rx="3" style="opacity:.75"/></g>')
            p.append(box(xx, 158, 40, 22, "p-slate", w, txt="", fs=12))
            p.append(arrow(xx + 20, 156, xx + 20, 138, "p-slate", 1.3))
            p.append(arrow(xx + 20, 94, xx + 20, 72, cl, 1.3))
        p.append(box(x0 + 16, 96, 192, 40, cl, "encoder × N", "every token sees all"))
    elif k == 1:
        for j, w in enumerate(["the", "cat", "sat"]):
            xx = x0 + 36 + j * 52
            p.append(box(xx, 158, 44, 22, "p-slate", w, txt="", fs=12))
            p.append(arrow(xx + 22, 156, xx + 22, 138, "p-slate", 1.3))
        p.append(box(x0 + 16, 96, 192, 40, cl, "decoder × N", "each token sees the past"))
        p.append(arrow(cx + 52, 94, cx + 52, 72, cl, 1.5))
        p.append(box(cx + 22, 48, 60, 22, cl, "on", txt="h", fs=13))
        p.append(txt(cx + 14, 63, "next token:", "sm", "end"))
    else:
        p.append(box(x0 + 10, 96, 96, 40, cl, "encoder", "reads"))
        p.append(box(x0 + 118, 96, 96, 40, "p-blue", "decoder", "writes"))
        p.append(arrow(x0 + 106, 116, x0 + 117, 116, cl, 1.8))
        for j, w in enumerate(["the", "cat"]):
            xx = x0 + 14 + j * 46
            p.append(box(xx, 158, 42, 22, "p-slate", w, txt="", fs=12))
            p.append(arrow(xx + 21, 156, xx + 21, 138, "p-slate", 1.3))
        for j, w in enumerate(["&lt;s&gt;", "le"]):
            xx = x0 + 122 + j * 46
            p.append(box(xx, 158, 42, 22, "p-slate", w, txt="", fs=12))
            p.append(arrow(xx + 21, 156, xx + 21, 138, "p-slate", 1.3))
        p.append(arrow(x0 + 166, 94, x0 + 166, 72, "p-blue", 1.5))
        p.append(box(x0 + 136, 48, 60, 22, "p-blue", "chat", txt="h", fs=13))
        p.append(txt(x0 + 130, 63, "next token:", "sm", "end"))
    p.append(f'<g class="{cl}">' + txt(cx, 200, uses, "pt", "middle", 12.5, 600) + "</g>")
    # attention patterns
    if k < 2:
        cs = 11
        gx = cx - 2 * cs
        p.append(grid(gx, 210, 4, 4, cs, (lambda i, j: True) if k == 0 else (lambda i, j: j <= i), cl))
        p.append(txt(cx + 2 * cs + 8, 236, "full" if k == 0 else "triangle", "sm"))
    else:
        cs = 10
        for g, (gx, ok, gc, lab) in enumerate([(x0 + 20, lambda i, j: True, cl, "enc"), (x0 + 92, lambda i, j: j <= i, "p-blue", "dec"),
                                               (x0 + 164, lambda i, j: True, "p-gold", "cross")]):
            p.append(grid(gx, 212, 3, 3, cs, ok, gc))
            p.append(txt(gx + 15, 258, lab, "sm", "middle"))
svg["three"] = "".join(p)

# ---------------------------------------------------------------- BERT
p = []
TOK = ["[CLS]", "the", "cat", "[MASK]", "on", "the", "mat", "[SEP]"]
xs = [16 + i * 72 for i in range(8)]
mi = 3
for i, (x, w) in enumerate(zip(xs, TOK)):
    cl = "p-gold" if i == mi else "p-slate"
    p.append(box(x, 190, 64, 24, cl, w, txt="h" if i == mi else "", fs=12))
    p.append(f'<g class="{"p-gold" if i == mi else "p-teal"}"><rect class="pd" x="{x + 18}" y="70" width="28" height="18" rx="3" style="opacity:{0.85 if i == mi else 0.45}"/></g>')
    p.append(arrow(x + 32, 108, x + 32, 92, "p-teal", 1.2))
    if i != mi:
        xm, xo = xs[mi] + 32, x + 32
        h = 150 + abs(i - mi) * 0
        p.append(f'<g class="p-gold"><path class="ps" d="M{xm},188 Q{(xm + xo) / 2},{152} {xo},188" style="stroke-width:1.4;opacity:.75"/></g>')
p.append(box(16, 108, 568, 40, "p-teal", "encoder × N: every token attends to every token", txt="h", fs=13))
p.append(arrow(xs[mi] + 32, 68, xs[mi] + 32, 48, "p-gold", 1.8))
p.append(box(xs[mi] - 4, 18, 72, 28, "p-gold", "sat", txt="h", fs=14))
p.append(txt(xs[mi] + 80, 37, "predict the hidden word from both sides", "sm"))
p.append(txt(16, 64, "one output vector per token", "sm"))
# 15 % panel
p.append(txt(604, 30, "15 % of tokens", "h", "start", 12.5))
p.append(txt(604, 46, "are chosen; then", "sm"))
for k, (pct, lab, cl) in enumerate([(80, "→ [MASK]", "p-gold"), (10, "→ random token", "p-orange"), (10, "→ unchanged", "p-slate")]):
    y = 62 + k * 46
    p.append(f'<g class="{cl}"><rect class="pd" x="604" y="{y}" width="{pct * 1.3}" height="14" rx="3"/></g>')
    p.append(txt(604, y + 31, f"{pct} % {lab}", "sm"))
svg["bert"] = "".join(p)

# ---------------------------------------------------------------- causal mask
p = []
W6 = ["the", "cat", "sat", "on", "the", "mat"]
cs = 30
for gx, cl, title, ok, foot in [(96, "p-teal", "Encoder: every token sees every token", lambda i, j: True, "all 36 scores kept"),
                                (456, "p-blue", "Decoder: token t sees tokens 1 … t", lambda i, j: j <= i, "21 kept, 15 set to −∞")]:
    p.append(f'<g class="{cl}">' + txt(gx + 90, 22, title, "pt h", "middle", 13.5) + "</g>")
    for j, w in enumerate(W6):
        p.append(txt(gx + j * cs + cs / 2, 48, w, "sm", "middle"))
        p.append(txt(gx - 6, 56 + j * cs + 19, w, "sm", "end"))
    p.append(grid(gx, 56, 6, 6, cs, ok, cl, 0.6))
    for i in range(6):
        for j in range(6):
            if not ok(i, j):
                p.append(cross_mark(gx + j * cs, 56 + i * cs, cs))
    p.append(txt(gx + 90, 258, foot, "h", "middle", 12.5))
p.append(txt(366, 140, "rows: queries", "sm", "middle"))
p.append(txt(366, 156, "columns: keys", "sm", "middle"))
svg["mask"] = "".join(p)

# ---------------------------------------------------------------- parallel training
p = []
INP, TGT = ["&lt;s&gt;", "the", "cat", "sat", "on"], ["the", "cat", "sat", "on", "mat"]
cxs = [170 + i * 118 for i in range(5)]
p.append(txt(10, 38, "next tokens", "h", "start", 12.5))
p.append(txt(10, 108, "one pass", "h", "start", 12.5))
p.append(txt(10, 174, "input", "h", "start", 12.5))
p.append(txt(10, 190, "(shifted right)", "sm"))
for i, x in enumerate(cxs):
    p.append(box(x - 40, 20, 80, 26, "p-green", TGT[i], txt="h", fs=13))
    p.append(box(x - 40, 156, 80, 26, "p-slate", INP[i], txt="", fs=13))
    p.append(arrow(x, 154, x, 132, "p-slate", 1.4))
    p.append(arrow(x, 84, x, 50, "p-green", 1.4))
    if i < 4:
        p.append(f'<g class="p-slate"><path class="ps" d="M{x + 40},{33} C{x + 66},{33} {x + 52},{169} {cxs[i + 1] - 40},{169}" style="stroke-width:1;stroke-dasharray:3 3;opacity:.55"/></g>')
p.append(box(cxs[0] - 44, 86, cxs[-1] - cxs[0] + 88, 44, "p-blue", "decoder with the causal mask", "position t sees tokens 1 … t and predicts token t + 1"))
p.append(txt(360, 204, "5 predictions and 5 losses from one forward pass; the dotted lines: each target is the next input", "sm", "middle"))
svg["parallel"] = "".join(p)

# ---------------------------------------------------------------- cross-attention
p = []
p.append(box(10, 30, 120, 50, "p-purple", "encoder", "Z: the black cat"))
p.append(box(160, 104, 160, 44, "p-gold", "cross-attention", txt="h"))
p.append(box(160, 192, 160, 46, "p-blue", "decoder stream H", "&lt;s&gt; le chat noir"))
p.append(arrow(130, 66, 172, 102, "p-purple", 1.8))
p.append(f'<g class="p-purple">' + txt(116, 102, "keys, values", "pt", "end", 12.5, 600) + "</g>")
p.append(arrow(240, 190, 240, 150, "p-blue", 1.8))
p.append(f'<g class="p-blue">' + txt(248, 176, "queries", "pt", "start", 12.5, 600) + "</g>")
p.append(arrow(240, 102, 240, 62, "p-gold", 1.8))
p.append(txt(248, 58, "added to the decoder's stream", "sm"))
gx, gy, cw, ch = 486, 60, 62, 36
p.append(txt(gx + 93, 22, "toy cross-attention weights", "h", "middle", 13))
for j, w in enumerate(SRC):
    p.append(txt(gx + j * cw + cw / 2, 52, w, "", "middle", 12.5, 600))
for i, w in enumerate(OUTS):
    lab = "writing " + w.replace("<", "&lt;").replace(">", "&gt;")
    p.append(txt(gx - 8, gy + i * ch + 23, lab, "", "end", 12.5, 600))
    for j in range(3):
        v = float(Wc[i][j])
        p.append(f'<g class="p-gold"><rect class="pd" x="{gx + j * cw + 1}" y="{gy + i * ch + 1}" width="{cw - 2}" height="{ch - 2}" rx="3" style="opacity:{0.1 + 0.85 * v:.2f}"/></g>')
        fill = "var(--ink)" if v < 0.55 else "var(--surface)"
        p.append(f'<text x="{gx + j * cw + cw / 2}" y="{gy + i * ch + 23}" text-anchor="middle" style="font-size:12.5px;font-weight:700;fill:{fill}">{v:.2f}</text>')
p.append(txt(gx + 93, gy + 4 * ch + 22, "rows: output tokens · columns: source tokens", "sm", "middle"))
p.append(txt(gx + 93, gy + 4 * ch + 38, "softmax of hand-set scores; each row sums to 1", "sm", "middle"))
svg["cross"] = "".join(p)

# ---------------------------------------------------------------- encoder block and decoder block
p = []
def stack(cx, items, top_y, step, title, sub):
    """items bottom to top: (label, class) ; returns svg and the y of each item"""
    s = [f'<g>{txt(cx, 20, title, "h", "middle", 14)}</g>', txt(cx, 37, sub, "sm", "middle")]
    ys = []
    n = len(items)
    for k, (lab, cl) in enumerate(items):
        y = top_y + (n - 1 - k) * step
        ys.append(y)
    bottom = ys[0] + 22 + 26
    s.append(arrow(cx, bottom, cx, ys[0] + 24, "p-slate", 1.4))
    s.append(txt(cx + 8, bottom - 2, "input", "sm"))
    for k, (lab, cl) in enumerate(items):
        y = ys[k]
        w = 170 if cl != "p-gold" else 120
        s.append(box(cx - w / 2, y, w, 22, cl, lab, txt="h" if cl != "p-gold" else "", fs=12.5))
        if k < n - 1:
            s.append(arrow(cx, y, cx, ys[k + 1] + 24, "p-slate", 1.3))
        if cl == "p-gold":   # residual: from below the sublayer to this Add & Norm
            yb = ys[k - 1] + 22 + 9
            s.append(f'<g class="p-slate"><path class="ps" d="M{cx},{yb} L{cx + 105},{yb} L{cx + 105},{y + 11} L{cx + 62},{y + 11}" style="stroke-width:1.2;opacity:.7"/></g>')
    s.append(arrow(cx, ys[-1], cx, ys[-1] - 16, "p-slate", 1.4))
    return "".join(s), ys
enc_items = [("multi-head attention", "p-purple"), ("Add &amp; Norm", "p-gold"), ("feed-forward", "p-teal"), ("Add &amp; Norm", "p-gold")]
dec_items = [("masked attention", "p-blue"), ("Add &amp; Norm", "p-gold"), ("cross-attention", "p-orange"), ("Add &amp; Norm", "p-gold"),
             ("feed-forward", "p-teal"), ("Add &amp; Norm", "p-gold")]
s1, _ = stack(150, enc_items, 146, 38, "Encoder block", "2 sublayers · about 12d² weights")
s2, ys = stack(540, dec_items, 70, 38, "Decoder block (2017)", "3 sublayers · about 16d² weights")
p += [s1, s2]
yc = ys[2] + 11
p.append(arrow(300, yc, 452, yc, "p-orange", 1.8))
p.append(f'<g class="p-orange">{txt(376, yc - 8, "Z from the encoder stack", "pt", "middle", 12, 600)}</g>')
p.append(txt(376, yc + 18, "(keys and values)", "sm", "middle"))
svg["decblock"] = "".join(p)

# ---------------------------------------------------------------- BLEU
p = []
x0, sc = 200, 400 / 30
p.append(txt(x0, 18, "BLEU, English → German (newstest2014)", "h", "start", 13))
p.append(txt(712, 18, "training cost", "h", "end", 13))
def sup(e):
    return "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] for ch in str(e))
for i, (name, b, fl) in enumerate(T2):
    y = 34 + i * 34
    cl = "p-blue" if name.startswith("Transformer") else "p-slate"
    p.append(txt(x0 - 8, y + 16, name, "", "end", 12.5, 600))
    p.append(f'<g class="{cl}"><rect class="pd" x="{x0}" y="{y}" width="{b * sc:.1f}" height="22" rx="3" style="opacity:{0.85 if cl == "p-blue" else 0.45}"/></g>')
    p.append(txt(x0 + b * sc + 6, y + 16, f"{b:g}", "h", "start", 12.5))
    e = int(math.floor(math.log10(fl))); m = fl / 10 ** e
    p.append(txt(712, y + 16, f"{m:.1f}·10{sup(e)} FLOPs", "sm", "end"))
ya = 34 + 5 * 34 + 4
p.append(f'<line x1="{x0}" y1="{ya}" x2="{x0 + 30 * sc}" y2="{ya}" style="stroke:var(--ink-2);stroke-width:1"/>')
for t in range(0, 31, 10):
    p.append(f'<line x1="{x0 + t * sc}" y1="{ya}" x2="{x0 + t * sc}" y2="{ya + 5}" style="stroke:var(--ink-2);stroke-width:1"/>')
    p.append(txt(x0 + t * sc, ya + 18, str(t), "sm", "middle"))
p.append(txt(x0 - 8, ya + 18, "gray: earlier systems", "sm", "end"))
svg["bleu"] = "".join(p)

# ---------------------------------------------------------------- T5
p = []
EX = [("translate English to German:", ["That is good."], "Das ist gut."),
      ("cola sentence:", ["John made Bill master of himself."], "acceptable"),
      ("rte sentence1:", ["A smaller proportion of Yugoslavia’s Italians were", "settled in Slovenia (…) sentence2: Slovenia has 3,000 inhabitants."], "not_entailment"),
      ("stsb sentence1:", ["Representatives for Puretunes could not immediately", "be reached … sentence2: Puretunes representatives could not …"], "3.2")]
for k, (pre, lines, outp) in enumerate(EX):
    y = 8 + k * 56
    p.append(f'<g class="p-slate"><rect class="pf" x="8" y="{y}" width="440" height="46" rx="7"/></g>')
    if len(lines) == 1:
        p.append(f'<text x="18" y="{y + 28}" style="font-size:12px"><tspan class="pt" style="font-weight:700" fill="currentColor">{pre}</tspan> {lines[0]}</text>'.replace('fill="currentColor"', ''))
    else:
        p.append(f'<text x="18" y="{y + 19}" style="font-size:12px"><tspan style="font-weight:700">{pre}</tspan> {lines[0]}</text>')
        p.append(f'<text x="18" y="{y + 36}" style="font-size:12px">{lines[1]}</text>')
    p.append(arrow(450, y + 23, 484, y + 23, "p-slate", 1.4))
    p.append(arrow(546, y + 23, 578, y + 23, "p-purple", 1.4))
    p.append(box(580, y + 8, 132, 30, "p-purple", outp, txt="h", fs=13))
p.append(box(486, 8, 58, 214, "p-purple", "T5", txt="h", fs=18))
p.append(txt(360, 233, "inputs and targets from Appendix D of Raffel et al., shortened (…)", "sm", "middle"))
# colour the prefixes
for k, (pre, _, _) in enumerate(EX):
    pass
svg["t5"] = "".join(p).replace('<tspan class="pt" style="font-weight:700" >', '<tspan style="font-weight:700">')

# ---------------------------------------------------------------- timeline
p = []
X = lambda y, m: 100 + (y + (m - 0.5) / 12 - 2017.3) * 80
LANES = [(70, "p-teal", "encoder-only", [("BERT", 2018, 10), ("RoBERTa", 2019, 7), ("ALBERT", 2019, 9), ("ELECTRA", 2020, 3, "start"), ("DeBERTa", 2020, 6)]),
         (150, "p-blue", "decoder-only", [("GPT", 2018, 6), ("GPT-2", 2019, 2), ("GPT-3", 2020, 5), ("ChatGPT", 2022, 11), ("LLaMA", 2023, 2), ("Llama 2", 2023, 7), ("Llama 3", 2024, 7)]),
         (230, "p-purple", "encoder–decoder", [("T5", 2019, 10), ("BART", 2019, 10), ("mT5", 2020, 10), ("Flan-T5", 2022, 10), ("Whisper", 2022, 12)])]
ox = X(2017, 6)
for yl, cl, name, items in LANES:
    p.append(f'<g class="{cl}"><path class="ps" d="M{ox:.1f},150 C{ox + 20:.1f},150 {ox + 4:.1f},{yl} {ox + 26:.1f},{yl} L712,{yl}" style="stroke-width:2.2;opacity:.75"/></g>')
    p.append(f'<g class="{cl}">{txt(ox + 30, yl - 34, name, "pt h", "start", 13)}</g>')
    for k, it in enumerate(items):
        lab, yy, mm = it[:3]
        anc = it[3] if len(it) > 3 else "middle"
        x = X(yy, mm)
        up = k % 2 == 0
        p.append(f'<g class="{cl}"><circle class="pd" cx="{x:.1f}" cy="{yl}" r="5"/></g>')
        p.append(txt(round(x - 4 if anc == "start" else x, 1), yl - 11 if up else yl + 21, lab, "", anc, 12, 600))
p.append(f'<g class="p-slate"><circle class="pd" cx="{ox:.1f}" cy="150" r="7"/></g>')
p.append(txt(ox - 12, 146, "Transformer", "h", "end", 12.5))
p.append(txt(ox - 12, 162, "June 2017", "sm", "end"))
for yy in range(2018, 2025):
    x = X(yy, 0.5)
    p.append(f'<line x1="{x:.1f}" y1="266" x2="{x:.1f}" y2="271" style="stroke:var(--ink-2);stroke-width:1"/>')
    p.append(txt(round(x, 1), 286, str(yy), "sm", "middle"))
p.append(f'<line x1="{X(2017, 6):.1f}" y1="266" x2="712" y2="266" style="stroke:var(--ink-2);stroke-width:1"/>')
svg["timeline"] = "".join(p)

# ---------------------------------------------------------------- paste
SIZES = {"decblock": (720, 330)}
for key, body in svg.items():
    uid = f'data-id="c11-s06-{key}"'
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
print(json.dumps({k: out[k] for k in ("maskex", "count", "bleu")}, indent=None)[:1500])
