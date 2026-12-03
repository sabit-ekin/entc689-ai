"""Section 11.9 (decoding: temperature, top-k and top-p): every number used in the section and its figures.
   Writes fig119.json and pastes the figures into site/lectures/ch11/09-decoding.html:
     temp     "I like red ___": softmax of five logits at T = 0.5, 1, 2 and the entropy in bits
     beam     greedy against beam search on the toy tree of W.c11lib9 (probabilities and log-probabilities)
     lm       the word-bigram model of W.c11lib9, recounted here from its text: the distributions after "the", "on"
              and "cat", top-p 0.9 kept sets, the greedy loop and the frequency-penalty example, per-token probabilities
              of greedy text and of a sentence from the training text
     spec     speculative decoding on three words: the accept rule and the resampling distribution, checked exactly
     widgets  W.c11lib9 in site/js/widgets-ch11i.js, run with node, must agree with the numbers above
     svg      the figures (dull, topk, mask, spec, seven); the loop is the animation c11loop
       cd tools/figures && uv run --with numpy python fig119.py"""
import json
import math
import os
import re
import subprocess
import numpy as np

SIZES = {}
HTML = "../../site/lectures/ch11/09-decoding.html"
out = {}

# ---------------------------------------------------------------- the widget library, run with node
js = subprocess.run(["node", "-e", """
require('../../site/js/widgets-ch11i.js'); const L = Widgets.c11lib9;
const g = L.generate({greedy: true}, 1, 24), g1 = L.generate({greedy: true, alpha: 1}, 1, 24), g5 = L.generate({greedy: true, alpha: 0.5}, 1, 24);
const keep = {}; ['the', 'on', 'cat', 'a'].forEach(w => { keep[w] = L.topP(L.lmProbs(w), 0.9); });
console.log(JSON.stringify({TEXT: L.TEXT, V: L.V, LAM: L.LAM, RED: L.RED, TREE: L.TREE, b1: L.beamSearch(1, 3).beams, b2: L.beamSearch(2, 3).beams,
  b3: L.beamSearch(3, 3).beams, greedy: g.words, g1: g1.words, g5: g5.words, st: [L.textStats(g.words), L.textStats(g1.words), L.textStats(g5.words)],
  keep, pThe: L.lmProbs('the'), pOn: L.lmProbs('on'), pCat: L.lmProbs('cat'),
  dials: Object.fromEntries([['T0.3', {T: 0.3}], ['T2', {T: 2}], ['k1', {T: 1, k: 1}], ['k3', {T: 1, k: 3}], ['p0.5', {T: 1, P: 0.5}], ['p0.95', {T: 1, P: 0.95}]]
    .map(([k, o]) => [k, L.generate(o, 1, 5, 'the').words.slice(1).join(' ')]))}));"""], capture_output=True, text=True, check=True)
J = json.loads(js.stdout)

# ---------------------------------------------------------------- temperature
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max())
    return e / e.sum()
H = lambda p: float(-(p[p > 0] * np.log2(p[p > 0])).sum())
RW, RZ = J["RED"]["words"], np.array(J["RED"]["z"])
out["temp"] = {str(T): {"p": softmax(RZ, T).round(3).tolist(), "H": H(softmax(RZ, T))} for T in (0.5, 1, 2)}
out["temp"]["Hmax"] = math.log2(5)

# ---------------------------------------------------------------- greedy and beam search
TREE = {k: v for k, v in J["TREE"].items()}
def beam(B, steps=3):
    beams = [((), 1.0)]
    for _ in range(steps):
        cand = [(w + (x,), p * q) for w, p in beams for x, q in TREE.get(" ".join(w), [])]
        cand.sort(key=lambda c: -c[1])
        beams = cand[:B]
    return beams
for B, key in ((1, "b1"), (2, "b2"), (3, "b3")):
    mine = beam(B)
    assert [" ".join(w) for w, _ in mine] == [" ".join(b["w"]) for b in J[key]]
    assert np.allclose([p for _, p in mine], [b["p"] for b in J[key]])
g, b = beam(1)[0], beam(2)[0]
allseq = []
def walk(pref, p):
    ch = TREE.get(" ".join(pref), [])
    if not ch or len(pref) == 3: allseq.append((pref, p)); return
    for x, q in ch: walk(pref + (x,), p * q)
walk((), 1.0)
best = max(allseq, key=lambda s: s[1])
out["beam"] = {"greedy": " ".join(g[0]), "pg": g[1], "lg": math.log(g[1]), "beam2": " ".join(b[0]), "pb": b[1], "lb": math.log(b[1]),
               "best": " ".join(best[0]), "pbest": best[1], "n_seq": len(allseq)}
assert best[0] == b[0]

# ---------------------------------------------------------------- the bigram model, recounted
TOK = J["TEXT"].split(" ")
V = []
for w in TOK:
    if w not in V: V.append(w)
assert V == J["V"]
IX = {w: i for i, w in enumerate(V)}
C = np.zeros((len(V), len(V)))
for a, b_ in zip(TOK, TOK[1:]): C[IX[a], IX[b_]] += 1
LAM = J["LAM"]
P = lambda prev, T=1.0: softmax(np.log(C[IX[prev]] + LAM), T)
order = lambda p: sorted(range(len(p)), key=lambda i: (-p[i], i))
def topp(p, P_):
    m, c = np.zeros(len(p)), 0.0
    for i in order(p):
        m[i] = 1; c += p[i]
        if c >= P_ - 1e-12: break
    return m
for w, key in (("the", "pThe"), ("on", "pOn"), ("cat", "pCat")):
    assert np.allclose(P(w), J[key], atol=1e-12)
for w in ("the", "on", "cat", "a"):
    assert (topp(P(w), 0.9) == np.array(J["keep"][w])).all()
pc = P("cat"); mc = topp(pc, 0.9); qc = pc * mc / (pc * mc).sum()
z_the = np.log(C[IX["the"]] + LAM)
out["lm"] = {"n_tok": len(TOK), "n_V": len(V), "n_sent": TOK.count("."), "lam": LAM,
             "the": {"top": [[V[i], float(P("the")[i])] for i in order(P("the"))[:7]], "count": int(C[IX["the"]].sum()), "keep90": int(topp(P("the"), 0.9).sum())},
             "on": {"top": [[V[i], float(P("on")[i])] for i in order(P("on"))[:3]], "keep90": int(topp(P("on"), 0.9).sum()),
                    "tail": float(1 - P("on")[IX["the"]])},
             "cat": {"p": [[V[i], float(pc[i])] for i in order(pc)[:4]], "mass": float((pc * mc).sum()), "q": [[V[i], float(qc[i])] for i in order(qc)[:4]],
                     "cum": np.cumsum([pc[i] for i in order(pc)[:4]]).tolist()},
             "z_cat": float(z_the[IX["cat"]]), "z_dog": float(z_the[IX["dog"]]), "z_bird": float(z_the[IX["bird"]]),
             "greedy": " ".join(J["greedy"]), "g1": " ".join(J["g1"]), "g5": " ".join(J["g5"]), "stats": J["st"]}
# top-k = 3 on the two contexts
for w in ("the", "on"):
    p = P(w); o = order(p)
    out["lm"][w]["k3"] = [[V[i], float(p[i])] for i in o[:3]]; out["lm"][w]["k3mass"] = float(sum(p[i] for i in o[:3]))
# the most likely text is not human text: per-token probability of a training sentence and of greedy text
hum = "the dog ran to the park . a girl threw a ball in the park .".split(" ")
ph = [float(P(a)[IX[b_]]) for a, b_ in zip(hum, hum[1:])]
gw = J["greedy"][:len(hum)]
pg = [float(P(a)[IX[b_]]) for a, b_ in zip(gw, gw[1:])]
out["dull"] = {"human": ph, "greedy": pg, "mh": float(np.mean(ph)), "mg": float(np.mean(pg)), "words_h": hum, "words_g": gw}

# ---------------------------------------------------------------- speculative decoding, exactly
pT, qD = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.6, 0.2])      # target and draft over three words
acc = np.minimum(1, pT / qD)
rej = float((qD * (1 - acc)).sum())
res = np.maximum(0, pT - qD); res = res / res.sum()
final = qD * acc + rej * res
assert np.allclose(final, pT)
out["spec"] = {"p": pT.tolist(), "q": qD.tolist(), "acc": acc.tolist(), "rej": rej, "res": res.tolist(), "final": final.tolist()}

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

def bars(x0, y0, vals, w=8, gap=3, hmax=34, cls="p-blue"):
    m = max(vals)
    return "".join(f'<g class="{cls}"><rect class="pd" x="{x0 + k * (w + gap):.1f}" y="{y0 - hmax * v / m:.1f}" width="{w}" height="{hmax * v / m:.1f}" rx="1"/></g>' for k, v in enumerate(vals))

# ---------------------------------------------------------------- dull: per-token probability, greedy vs human-written
p = []
D = out["dull"]
Xd = lambda k: 70 + 42 * k
Yd = lambda v: 176 - 150 * v
for v in (0, 0.25, 0.5, 0.75, 1):
    p.append(line(60, Yd(v), 700, Yd(v), "stroke:var(--line);stroke-width:1")); p.append(txt(54, Yd(v) + 4, f"{v:g}", "sm", "end"))
def series(vals, words, cls, dash, dy):
    pts = [(Xd(k), Yd(v)) for k, v in enumerate(vals)]
    s_ = path(pts, cls, 2.6, dash) + "".join(f'<g class="{cls}"><circle class="pd" cx="{x:.1f}" cy="{y:.1f}" r="3.4"/></g>' for x, y in pts)
    s_ += "".join(f'<g class="{cls}">{txt(f"{Xd(k):.1f}", dy, w, "pt", "middle", 11.5)}</g>' for k, w in enumerate(words[1:]))
    return s_
p.append(series(D["greedy"], D["words_g"], "p-gold", None, 196))
p.append(series(D["human"], D["words_h"], "p-teal", "6 4", 212))
p.append(f'<g class="p-gold">{txt(70, 16, f"greedy text: every word the likeliest (mean {D[chr(109)+chr(103)]:.2f}), and a loop", "pt", "start", 12.5, 700)}</g>')
p.append(f'<g class="p-teal">{txt(70, 32, f"a sentence of the training text (mean {D[chr(109)+chr(104)]:.2f}): often a less likely word", "pt", "start", 12.5, 700)}</g>')
p.append(txt(30, 100, "p(word)", "sm", "middle").replace("<text", '<text transform="rotate(-90 30 100)"'))
svg["dull"] = "".join(p)
SIZES["dull"] = (720, 220)

# ---------------------------------------------------------------- topk: one k, two contexts
p = []
for col, (w, title, note) in enumerate((("the", "after “the”: flat", "k = 3 drops good words"), ("on", "after “on”: peaked", "k = 3 lets in two junk words"))):
    x0 = 20 + 360 * col
    pr = P(w); o = order(pr)[:9]
    Yk = lambda v: 176 - 140 * v
    p.append(txt(x0 + 160, 18, title, "ink", "middle", 14, 700))
    p.append(line(x0, 176, x0 + 330, 176, "stroke:var(--ink-2);stroke-width:1"))
    for j, i in enumerate(o):
        on = j < 3
        c = "p-blue" if on else "p-slate"
        x = x0 + 6 + 36 * j
        p.append(f'<g class="{c}" style="opacity:{1 if on else 0.45}"><rect class="pd" x="{x}" y="{Yk(pr[i]):.1f}" width="28" height="{176 - Yk(pr[i]):.1f}" rx="2"/>'
                 f'{txt(x + 14, f"{Yk(pr[i]) - 4:.1f}", f"{pr[i]:.3f}".lstrip("0"), "pt", "middle", 10.5, 700)}</g>')
        p.append(txt(x + 14, 190, V[i], "ink" if on else "sm", "middle", 11))
    p.append(f'<g class="p-orange"><line class="ps" x1="{x0 + 6 + 36 * 3 - 4}" x2="{x0 + 6 + 36 * 3 - 4}" y1="30" y2="182" style="stroke-width:2;stroke-dasharray:5 3"/>{txt(x0 + 6 + 36 * 3, 42, "k = 3", "pt", "start", 12.5, 700)}</g>')
    p.append(f'<g class="p-orange">{txt(x0 + 160, 210, note, "pt", "middle", 12.5, 700)}</g>')
svg["topk"] = "".join(p)
SIZES["topk"] = (720, 218)

# ---------------------------------------------------------------- mask: constrained decoding
p = []
p.append(f'<g class="p-slate"><rect class="pf" x="8" y="24" width="300" height="40" rx="8"/></g>')
p.append(txt(20, 49, '{"name": "Ada", "age": ', "ink", "start", 14))
p.append(txt(158, 16, "output so far", "sm", "middle"))
p.append(txt(158, 88, "the schema says: age is an integer", "sm", "middle"))
p.append(arrow(310, 44, 352, 44, "p-slate", 2.2))
cand = [('"', 0.34, False), ("thirty", 0.22, False), ("3", 0.18, True), ("4", 0.11, True), ("}", 0.09, False), ("null", 0.06, False)]
Ym = lambda v: 150 - 300 * v
okm = sum(v for _, v, ok in cand if ok)
for j, (tk, v, ok) in enumerate(cand):
    x = 366 + 56 * j
    c = "p-green" if ok else "p-rose"
    p.append(f'<g class="{c}" style="opacity:{1 if ok else 0.55}"><rect class="pd" x="{x}" y="{Ym(v):.1f}" width="40" height="{150 - Ym(v):.1f}" rx="2"/>{txt(x + 20, f"{Ym(v) - 4:.1f}", f"{v:.2f}".lstrip("0"), "pt", "middle", 11, 700)}</g>')
    p.append(txt(x + 20, 168, tk, "ink", "middle", 13))
    if not ok:
        p.append(f'<line x1="{x + 4}" x2="{x + 36}" y1="163" y2="163" style="stroke:var(--p-rose);stroke-width:2"/>')
p.append(txt(530, 192, f"mask: logits of forbidden tokens set to −∞; renormalize: “3” {0.18 / okm:.2f}, “4” {0.11 / okm:.2f}", "sm", "middle"))
p.append(txt(8, 120, "Each step, a grammar or a schema", "sm")); p.append(txt(8, 136, "lists the tokens that may come next;", "sm"))
p.append(txt(8, 152, "the others get probability 0.", "sm"))
svg["mask"] = "".join(p)
SIZES["mask"] = (720, 200)
out["mask"] = {"ok": okm, "q3": 0.18 / okm, "q4": 0.11 / okm}

# ---------------------------------------------------------------- spec: speculative decoding
p = []
p.append(txt(8, 20, "Ordinary decoding: one pass of the big model per token", "ink", "start", 13, 700))
for k in range(5):
    p.append(box(8 + 92 * k, 30, 84, 34, "p-purple", f"big pass {k + 1}", txt="", fs=12))
p.append(txt(476, 52, "5 big passes for 5 tokens", "sm"))
p.append(txt(8, 96, "Speculative decoding: a small draft model guesses, the big model checks all guesses in one pass", "ink", "start", 13, 700))
for k, w in enumerate(["the", "cat", "sat", "in"]):
    p.append(box(8 + 64 * k, 108, 58, 30, "p-teal", w, txt="", fs=12.5))
p.append(txt(140, 154, "draft: 4 cheap guesses", "sm", "middle"))
p.append(arrow(266, 123, 290, 123, "p-slate", 2.2))
p.append(box(292, 106, 130, 34, "p-purple", "one big pass", txt="", fs=12.5))
p.append(arrow(423, 123, 447, 123, "p-slate", 2.2))
for k, (w, ok) in enumerate([("the", 1), ("cat", 1), ("sat", 1), ("on", 0)]):
    p.append(box(449 + 64 * k, 108, 58, 30, "p-green" if ok else "p-orange", w, txt="", fs=12.5))
p.append(txt(577, 154, "3 accepted; the 4th replaced", "sm", "middle"))
p.append(txt(8, 184, "Accept a guessed token x with probability min(1, p(x) / q(x)); if it is rejected, sample from max(0, p − q), renormalized.", "sm"))
p.append(txt(8, 200, "p: the big model, q: the draft. The output has exactly the big model's distribution, in fewer big passes.", "sm"))
svg["spec"] = "".join(p)
SIZES["spec"] = (720, 208)

# ---------------------------------------------------------------- dials: temperature, top-k and top-p on one sentence
p = []
def topk_m(pr, k):
    m = np.zeros(len(pr)); m[order(pr)[:k]] = 1; return m
p1 = P("the"); o12 = order(p1)[:12]
rows = {"temp": [("T = 0.3", P("the", 0.3), np.ones(len(V)), "T0.3"), ("T = 2", P("the", 2.0), np.ones(len(V)), "T2")],
        "k": [("k = 1", p1, topk_m(p1, 1), "k1"), ("k = 3", p1, topk_m(p1, 3), "k3")],
        "p": [("p = 0.5", p1, topp(p1, 0.5), "p0.5"), ("p = 0.95", p1, topp(p1, 0.95), "p0.95")]}
cols = [("temp", "p-orange", "Temperature", "sharpens or flattens"), ("k", "p-blue", "Top-k", "keeps the k likeliest words"),
        ("p", "p-purple", "Top-p", "smallest set holding p")]
dials = {}
p.append(txt(360, 15, "The next words after “the cat sat on the”, from the section’s bigram model (the 12 likeliest of 40)", "sm", "middle"))
for c_, (key, cls, title, sub) in enumerate(cols):
    x0 = 8 + 240 * c_
    p.append(f'<g class="{cls}"><rect class="pf" x="{x0}" y="24" width="224" height="232" rx="10" style="stroke-width:1.4"/></g>')
    ix, iy = x0 + 12, 32
    if key == "temp":     # a gauge
        p.append(f'<g class="{cls}"><path class="ps" d="M{ix},{iy + 24} A14,14 0 0 1 {ix + 28},{iy + 24}" style="stroke-width:3"/><line class="ps" x1="{ix + 14}" y1="{iy + 24}" x2="{ix + 23}" y2="{iy + 13}" style="stroke-width:2.4"/><circle class="pd" cx="{ix + 14}" cy="{iy + 24}" r="2.6"/></g>')
    elif key == "k":      # three bars kept, two dropped
        for j, hh in enumerate((22, 18, 14, 10, 7)):
            p.append(f'<g class="{cls if j < 3 else "p-slate"}" style="opacity:{1 if j < 3 else 0.45}"><rect class="pd" x="{ix + j * 6}" y="{iy + 26 - hh}" width="4.5" height="{hh}"/></g>')
    else:                 # a stacked bar cut at p
        for j, ww in enumerate((10, 7, 5, 3, 2, 1.5)):
            xx = ix + sum((10, 7, 5, 3, 2, 1.5)[:j])
            p.append(f'<g class="{cls if j < 4 else "p-slate"}" style="opacity:{1 if j < 4 else 0.45}"><rect class="pd" x="{xx}" y="{iy + 10}" width="{ww - 0.6}" height="12"/></g>')
        p.append(f'<line x1="{ix + 25}" x2="{ix + 25}" y1="{iy + 4}" y2="{iy + 28}" style="stroke:var(--ink);stroke-width:1.4;stroke-dasharray:3 2"/>')
    p.append(f'<g class="{cls}">{txt(x0 + 50, 47, title, "pt", "start", 15, 700)}</g>')
    p.append(txt(x0 + 50, 62, sub, "sm"))
    for r_, (lab, pr, m, sk) in enumerate(rows[key]):
        y0 = 76 + 90 * r_
        n_kept = int(m.sum())
        p.append(txt(x0 + 12, y0 + 12, lab, "ink", "start", 12.5, 700))
        p.append(txt(x0 + 212, y0 + 12, "all 40 words" if key == "temp" else f"keeps {n_kept} word{'s' if n_kept > 1 else ''}", "sm", "end"))
        for j, i in enumerate(o12):
            on = m[i] > 0
            hgt = 40 * pr[i] / 0.45
            p.append(f'<g class="{cls if on else "p-slate"}" style="opacity:{1 if on else 0.4}"><rect class="pd" x="{x0 + 14 + 16.5 * j:.1f}" y="{y0 + 58 - hgt:.1f}" width="12" height="{hgt:.1f}" rx="1"/></g>')
        p.append(line(x0 + 12, y0 + 58, x0 + 212, y0 + 58, "stroke:var(--line);stroke-width:1"))
        p.append(txt(x0 + 12, y0 + 76, f"… {J['dials'][sk]}", "ink", "start", 11.5))
        dials[sk] = {"kept": n_kept, "top": float(max(pr * m) / (pr * m).sum()), "sample": J["dials"][sk]}
p.append(txt(360, 272, "bars: probability of each next word; grey: cut; text: one sampled continuation (seed 1)", "sm", "middle"))
svg["dials"] = "".join(p)
SIZES["dials"] = (720, 278)
out["dials"] = dials
out["dials_T"] = {"T0.3": float(P("the", 0.3)[IX["cat"]]), "T2": float(P("the", 2.0)[IX["cat"]])}

# ---------------------------------------------------------------- seven: the settings at a glance
p = []
cards = [("max_tokens", "p-slate", "caps the output length", "1 to the model’s limit"),
         ("temperature", "p-orange", "sharpens or flattens", "0 to 2 (OpenAI)"),
         ("top_p", "p-purple", "keeps the top mass p", "0 to 1"),
         ("top_k", "p-blue", "keeps the k likeliest", "a whole number ≥ 1"),
         ("frequency_penalty", "p-rose", "lowers a word per use", "−2 to 2 (OpenAI)"),
         ("presence_penalty", "p-teal", "lowers a used word once", "−2 to 2 (OpenAI)"),
         ("stop", "p-gold", "ends at a given string", "up to 4 strings (OpenAI)")]
pos7 = [(8 + 178 * k, 8) for k in range(4)] + [(97 + 178 * k, 150) for k in range(3)]
for (name, cls, what, rng_), (x0, y0) in zip(cards, pos7):
    p.append(f'<g class="{cls}"><rect class="pf" x="{x0}" y="{y0}" width="170" height="134" rx="10" style="stroke-width:1.4"/></g>')
    p.append(f'<g class="{cls}"><text class="pt" x="{x0 + 85}" y="{y0 + 21}" text-anchor="middle" style="font-family:var(--mono);font-size:13px;font-weight:700">{name}</text></g>')
    dx, dy = x0 + 14, y0 + 32           # drawing area 142 x 52
    d = []
    if name == "max_tokens":
        for k in range(6):
            on = k < 4
            d.append(f'<g class="{cls if on else "p-slate"}" style="opacity:{1 if on else 0.35}"><rect class="pf" x="{dx + k * 24}" y="{dy + 14}" width="20" height="20" rx="4"/></g>')
        d.append(f'<line x1="{dx + 94}" x2="{dx + 94}" y1="{dy + 4}" y2="{dy + 44}" style="stroke:var(--ink);stroke-width:1.6;stroke-dasharray:3 2"/>')
        d.append(txt(dx + 98, dy + 10, "limit", "sm"))
    elif name == "temperature":
        for side, vals in ((0, softmax(RZ, 0.4)), (1, softmax(RZ, 3.0))):
            for j, v in enumerate(vals):
                hh = 40 * v / 0.95
                d.append(f'<g class="{cls}"><rect class="pd" x="{dx + side * 78 + j * 12}" y="{dy + 46 - hh:.1f}" width="9" height="{hh:.1f}"/></g>')
        d.append(txt(dx + 28, dy + 8, "low T", "sm", "middle")); d.append(txt(dx + 106, dy + 8, "high T", "sm", "middle"))
    elif name in ("top_p", "top_k"):
        vals = [0.30, 0.22, 0.15, 0.11, 0.08, 0.06, 0.04, 0.025, 0.015]
        if name == "top_p":
            c_ = np.cumsum(vals); kept = int(np.searchsorted(c_, 0.8 - 1e-12)) + 1
        else:
            kept = 3
        for j, v in enumerate(vals):
            on = j < kept
            hh = 44 * v / 0.30
            d.append(f'<g class="{cls if on else "p-slate"}" style="opacity:{1 if on else 0.4}"><rect class="pd" x="{dx + j * 15}" y="{dy + 48 - hh:.1f}" width="11" height="{hh:.1f}"/></g>')
        if name == "top_p":
            cum = np.cumsum(vals)
            d.append(path([(dx + 5.5 + j * 15, dy + 48 - 44 * c_) for j, c_ in enumerate(cum)], cls, 1.6))
            d.append(txt(dx + kept * 15 + 2, dy + 34, "sum ≥ 0.8", "sm"))
        else:
            d.append(txt(dx + 46, dy + 8, "k = 3", "sm"))
    elif name == "frequency_penalty":
        for k, (w, c_) in enumerate((("cat", 3), ("sat", 1), ("dog", 0))):
            d.append(f'<g class="{cls}"><rect class="pf" x="{dx + k * 48}" y="{dy + 6}" width="42" height="20" rx="4"/></g>')
            d.append(txt(dx + 21 + k * 48, dy + 20, w, "ink", "middle", 11.5))
    elif name == "presence_penalty":
        for k, (w, used) in enumerate((("cat", 1), ("sat", 1), ("dog", 0))):
            d.append(f'<g class="{cls if used else "p-green"}"><rect class="pf" x="{dx + k * 48}" y="{dy + 6}" width="42" height="20" rx="4"/></g>')
            d.append(txt(dx + 21 + k * 48, dy + 20, w, "ink", "middle", 11.5))
            d.append(txt(dx + 21 + k * 48, dy + 42, "−α" if used else "new", "sm", "middle", 11.5))
    else:  # stop
        d.append(txt(dx, dy + 16, "Answer: 42", "ink", "start", 12))
        d.append(f'<g class="{cls}"><rect class="pf" x="{dx + 72}" y="{dy + 4}" width="62" height="17" rx="3"/></g>')
        d.append(txt(dx + 103, dy + 16, "\\n\\nUser:", "ink", "middle", 10.5))
        d.append(txt(dx, dy + 40, "output ends before it", "sm"))
    p.append("".join(d))
    if name == "frequency_penalty":
        p.append(f'<g class="{cls}">' + "".join(txt(dx + 21 + k * 48, dy + 42, lab, "pt", "middle", 11.5, 700) for k, lab in enumerate(("−3α", "−1α", "0"))) + "</g>")
    p.append(txt(x0 + 85, y0 + 102, what, "sm", "middle"))
    p.append(f'<g class="{cls}">{txt(x0 + 85, y0 + 122, rng_, "pt", "middle", 12, 700)}</g>')
svg["seven"] = "".join(p)
SIZES["seven"] = (720, 292)

json.dump(out, open("fig119.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("temp", "beam", "spec", "mask")}))
print("dull means", out["dull"]["mg"], out["dull"]["mh"])

# ---------------------------------------------------------------- the text must hold these numbers; paste
if not os.path.exists(HTML):
    print("no HTML yet"); raise SystemExit
html = open(HTML).read()
T_ = out["temp"]; Bm = out["beam"]; Lm = out["lm"]; Sp = out["spec"]
need = [
    *[f"{v:.3f}" for v in T_["0.5"]["p"][:2]], *[f"{v:.3f}" for v in T_["1"]["p"][:2]], *[f"{v:.3f}" for v in T_["2"]["p"][:2]],
    f"{T_['0.5']['H']:.2f} bits", f"{T_['1']['H']:.2f} bits", f"{T_['2']['H']:.2f} bits", f"{T_['Hmax']:.2f}",
    f"{Bm['pg']:.3f}", f"{Bm['pb']:.3f}", f"{Bm['lg']:.2f}", f"{Bm['lb']:.2f}",
    f"{Lm['n_tok']}", f"{Lm['n_sent']}", f"{Lm['n_V']}",
    f"{Lm['the']['top'][0][1]:.3f}", f"{Lm['on']['top'][0][1]:.3f}", f"{Lm['the']['keep90']} words", f"{Lm['cat']['mass']:.3f}",
    *[f"{v[1]:.3f}" for v in Lm["cat"]["p"][:2]], *[f"{v[1]:.3f}" for v in Lm["cat"]["q"][:2]],
    *[f"{v:.3f}" for v in Lm["cat"]["cum"]],
    f"{Lm['z_cat']:.2f}", f"{Lm['z_cat'] - 1:.2f}", f"{Lm['z_bird']:.2f}",
    f"{Lm['stats'][0]['rep']}", f"{Sp['rej']:.1f}",
    f"{out['dials_T']['T0.3']:.3f}", f"{out['dials_T']['T2']:.3f}", f"keeps {out['dials']['p0.5']['kept']} words", f"{out['dials']['p0.95']['kept']} words",
]
missing = [n_ for n_ in need if n_ not in html]
if missing:
    print("NOT IN THE TEXT:", missing)
for key, body in svg.items():
    uid = f'data-id="c11-s09-{key}"'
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
