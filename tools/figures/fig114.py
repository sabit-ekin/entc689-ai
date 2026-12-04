"""Section 11.4 (positional encoding): every number used in the section, its figures and its widgets.
   Writes fig114.json and pastes the figures into site/lectures/ch11/04-positional-encoding.html:
     order    "the dog bit the man" vs "the man bit the dog" through one seeded attention layer:
              without positions "dog" gets the same output in both sentences; with sinusoidal positions it does not
     ex       the worked example: d = 4, positions 0, 1, 2, the three dot products
     pe32     d = 32, positions 0..49 (the simulation c11pe): length, dot products against the offset, distances,
              the predict question (p10.p13 = p40.p43)
     bits     positions 0..15 in 4-bit binary (figure)
     waves    the dimensions 0, 4, 8, 12 of d = 32 over positions 0..47 (figure; also the clocks of c11clock)
     dot      the curve p_t . p_{t+k} for k = 0..49 (figure)
     rot      check: p_{t+k} = R(k omega_i) p_t for every pair, t = 0..199
     rope     worked example of rotary embeddings, theta = 0.5; shifting both positions keeps the score
     alibi    the ALiBi bias matrix, slope 0.5, six tokens (figure)
     learned  size of the learned position tables of BERT-base, GPT-2 small and GPT-3
     svg      the six figures (order, bits, waves, dot, rotate, alibi), pasted into the units that hold them
       cd tools/figures && uv run --with numpy python fig114.py"""
import json
import numpy as np

r = lambda a, n=3: np.round(np.asarray(a, dtype=float), n).tolist()
out = {}

def pe(T, d, base=10000.0):
    """Sinusoidal positional encoding, T x d: sin in even columns, cos in odd columns (Vaswani et al., 2017)."""
    t = np.arange(T)[:, None]
    w = base ** (-np.arange(0, d, 2) / d)          # omega_i = 1 / base^(2i/d), i = 0 .. d/2 - 1
    P = np.zeros((T, d))
    P[:, 0::2] = np.sin(t * w)
    P[:, 1::2] = np.cos(t * w)
    return P, w

def softmax_rows(S):
    Z = S - S.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

# ---------------------------------------------------------------- order: dog bit man / man bit dog
rng = np.random.default_rng(114)
d_o = 8
vocab = {w: rng.standard_normal(d_o) for w in ["the", "dog", "bit", "man"]}
WQ, WK, WV = (rng.standard_normal((d_o, d_o)) / np.sqrt(d_o) for _ in range(3))
def layer(words, P=None):
    X = np.stack([vocab[w] for w in words])
    if P is not None:
        X = X + P[:len(words)]
    A = softmax_rows((X @ WQ) @ (X @ WK).T / np.sqrt(d_o))
    return A @ (X @ WV)
s1, s2 = ["the", "dog", "bit", "the", "man"], ["the", "man", "bit", "the", "dog"]
H1, H2 = layer(s1), layer(s2)
P8, _ = pe(5, d_o)
G1, G2 = layer(s1, P8), layer(s2, P8)
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
out["order"] = {
    "no_pos_dog_maxdiff": float(np.abs(H1[1] - H2[4]).max()),             # dog is word 2 in s1, word 5 in s2
    "no_pos_rows_permuted": bool(np.allclose(H1[[0, 4, 2, 3, 1]], H2)),
    "pos_dog_cos": round(cos(G1[1], G2[4]), 3),
    "pos_dog_maxdiff": round(float(np.abs(G1[1] - G2[4]).max()), 3),
}

# ---------------------------------------------------------------- worked example, d = 4
P4, w4 = pe(3, 4)
out["ex"] = {
    "omega": r(w4, 4), "p": r(P4, 3),
    "dot01": round(float(P4[0] @ P4[1]), 3), "dot12": round(float(P4[1] @ P4[2]), 3),
    "dot02": round(float(P4[0] @ P4[2]), 3), "norm": r(np.linalg.norm(P4, axis=1), 3),
    "cos1": round(float(np.cos(1)), 3), "cos2": round(float(np.cos(2)), 3),
    "cos001": round(float(np.cos(0.01)), 5), "cos002": round(float(np.cos(0.02)), 5),
}

# ---------------------------------------------------------------- d = 32: the simulation and the predict question
T32, d32 = 50, 32
P32, w32 = pe(T32, d32)
D32 = P32 @ P32.T
out["pe32"] = {
    "T": T32, "d": d32, "omega_first": r(w32[:5], 4), "omega_last": float(w32[-1]),
    "norm": r(np.unique(np.round(np.linalg.norm(P32, axis=1), 9)), 4),
    "dot_10_13": round(float(D32[10, 13]), 3), "dot_40_43": round(float(D32[40, 43]), 3),
    "dot_10_11": round(float(D32[10, 11]), 3), "dot_10_30": round(float(D32[10, 30]), 3),
    "self": round(float(D32[0, 0]), 3),
    "curve": r([np.cos(k * w32).sum() for k in range(T32)], 3),        # p_t . p_{t+k} = sum_i cos(k omega_i)
    "toeplitz": bool(all(np.allclose(np.diag(D32, k), np.diag(D32, k)[0]) for k in range(T32))),
    "unique_rows": int(len({tuple(np.round(row, 6)) for row in P32})),
    "nearest_is_neighbor": bool(all(abs(int(np.argsort(-D32[t])[1]) - t) == 1 for t in range(T32))),
    "P_check": r(P32[[0, 1, 7]], 4),
    "dist1": round(float(np.linalg.norm(P32[7] - P32[8])), 3), "dist10": round(float(np.linalg.norm(P32[7] - P32[17])), 3),
}

# ---------------------------------------------------------------- binary counter, 0..15
out["bits"] = [[(t >> b) & 1 for b in range(4)] for t in range(16)]     # bit 0 first

out["waves"] = {}

# ---------------------------------------------------------------- rotation check
def R(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])        # acts on (sin, cos): sin(a+b) = sin a cos b + cos a sin b
Pbig, wbig = pe(200, 32)
err = 0.0
for k in (1, 3, 17):
    for t in range(0, 200 - k):
        for i, wi in enumerate(wbig):
            pair = Pbig[t, 2 * i:2 * i + 2]
            err = max(err, float(np.abs(R(k * wi) @ pair - Pbig[t + k, 2 * i:2 * i + 2]).max()))
out["rot"] = {"max_err": err}

# ---------------------------------------------------------------- RoPE worked example
theta = 0.5
rot2 = lambda v, a: np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])
q, k = np.array([1.0, 0.0]), np.array([1.0, 0.0])
cases = {}
for m, n in [(3, 1), (7, 5), (1, 3), (4, 4)]:
    qm, kn = rot2(q, m * theta), rot2(k, n * theta)
    cases[f"{m},{n}"] = {"q": r(qm), "k": r(kn), "score": round(float(qm @ kn), 3)}
out["rope"] = {"theta": theta, "q": q.tolist(), "k": k.tolist(), "cases": cases,
               "cos1": round(float(np.cos(1.0)), 3)}
# a general check: random q, k in d = 8, scores depend on m - n only
rq, rk = rng.standard_normal(8), rng.standard_normal(8)
wr = 10000.0 ** (-np.arange(0, 8, 2) / 8)
def rope(v, pos):
    v2 = v.reshape(-1, 2)
    a = pos * wr
    return np.stack([np.cos(a) * v2[:, 0] - np.sin(a) * v2[:, 1], np.sin(a) * v2[:, 0] + np.cos(a) * v2[:, 1]], 1).ravel()
sc = {(m, n): float(rope(rq, m) @ rope(rk, n)) for m in range(12) for n in range(12)}
out["rope"]["relative_only"] = bool(all(abs(sc[(m, n)] - sc[(m + 1, n + 1)]) < 1e-9 for m in range(11) for n in range(11)))
out["rope"]["norm_kept"] = bool(np.isclose(np.linalg.norm(rope(rq, 9)), np.linalg.norm(rq)))

# ---------------------------------------------------------------- ALiBi bias, slope 0.5
slope, Ta = 0.5, 6
out["alibi"] = {"slope": slope, "B": [[(-slope * (i - j) if j <= i else None) for j in range(Ta)] for i in range(Ta)]}

# ---------------------------------------------------------------- learned tables
out["learned"] = {"bert": {"T": 512, "d": 768, "n": 512 * 768}, "gpt2": {"T": 1024, "d": 768, "n": 1024 * 768},
                  "gpt3": {"T": 2048, "d": 12288, "n": 2048 * 12288}}

# ================================================================ static SVG figures (pasted into the section)
BW = lambda w: max(34, 9.2 * len(w) + 14)
def words_row(words, y, x0, hl=None, cls_default="p-slate"):
    """A row of word boxes starting at x0; returns svg parts and the box centres."""
    parts, xs, x = [], [], x0
    for j, w in enumerate(words):
        wd = BW(w); cls = (hl or {}).get(j, cls_default)
        parts.append(f'<g class="{cls}"><rect class="pf" x="{x:.1f}" y="{y - 14}" width="{wd:.1f}" height="28" rx="6"/></g>'
                     f'<text class="{"h" if cls != cls_default else "ink"}" x="{x + wd / 2:.1f}" y="{y + 5}" text-anchor="middle">{w}</text>')
        xs.append(x + wd / 2); x += wd + 6
    return parts, xs, x - 6

svg = {}
# --- order: the same bag of vectors
p = []
p1, xs1, e1 = words_row(s1, 30, 150, {1: "p-blue", 4: "p-gold"})
p2, xs2, e2 = words_row(s2, 82, 150, {1: "p-gold", 4: "p-blue"})
p += ['<text class="h" x="10" y="35">Sentence A</text>', '<text class="h" x="10" y="87">Sentence B</text>'] + p1 + p2
p.append(f'<text class="sm" x="{e1 + 14:.1f}" y="35">the dog did it</text><text class="sm" x="{e2 + 14:.1f}" y="87">the man did it</text>')
p.append('<g class="f"><text class="h" x="10" y="148">Attention sees</text>')
bag, _, eb = words_row(["bit", "dog", "man", "the", "the"], 143, 150, {1: "p-blue", 2: "p-gold"})
p += bag
p.append(f'<text class="sm" x="{eb + 14:.1f}" y="148">the same set of vectors in both</text></g>')
p.append('<g class="f p-maroon"><text class="pt h" x="10" y="192">Output of "dog"</text>'
         f'<text class="ink" x="150" y="192">identical in A and B (they differ by less than 10⁻¹⁵: rounding)</text></g>')
assert out["order"]["no_pos_dog_maxdiff"] < 1e-15
svg["order"] = (720, 206, "".join(p))

# --- bits: a 4-bit binary counter
cols = ["p-blue", "p-teal", "p-gold", "p-purple"]
p, cw, x0, y0 = [], 33, 168, 34
p.append('<text class="sm" x="10" y="20">position t</text>')
for t in range(16):
    p.append(f'<text class="sm" x="{x0 + t * cw + cw / 2 - 1:.1f}" y="20" text-anchor="middle">{t}</text>')
for b in range(4):
    y = y0 + b * 34
    p.append(f'<g class="{cols[b]}"><text class="pt h" x="10" y="{y + 19}">bit {b}</text><text class="sm" x="58" y="{y + 19}">flips every {2 ** b}</text>')
    for t in range(16):
        on = out["bits"][t][b]
        p.append(f'<rect class="{"pf" if on else "ps"}" x="{x0 + t * cw + 2}" y="{y + 2}" width="{cw - 6}" height="26" rx="4" style="{"" if on else "stroke-width:1;opacity:.45"}"/>')
        p.append(f'<text class="{"pt h" if on else "sm"}" x="{x0 + t * cw + cw / 2 - 1:.1f}" y="{y + 20}" text-anchor="middle">{on}</text>')
    p.append('</g>')
p.append(f'<text class="sm" x="{x0}" y="{y0 + 4 * 34 + 16}">read down a column: every position has its own pattern</text>')
svg["bits"] = (720, 190, "".join(p))

# --- waves: four sin dimensions of d = 32 over positions 0..47
P32w, w32w = pe(48, 32)
p, xL, xR, sx = [], 170, 708, (708 - 170) / 47
for k, i in enumerate([0, 2, 4, 6]):
    yc, amp = 34 + k * 46, 16
    wi = w32w[i]
    pts = " ".join(f"{xL + u * sx / 4:.1f},{yc - amp * np.sin(wi * u / 4):.1f}" for u in range(0, 47 * 4 + 1))
    dots = "".join(f'<circle class="pd" cx="{xL + t * sx:.1f}" cy="{yc - amp * P32w[t, 2 * i]:.1f}" r="2.3"/>' for t in range(48))
    p.append(f'<g class="{cols[k]}"><line x1="{xL}" y1="{yc}" x2="{xR}" y2="{yc}" style="stroke:var(--line);stroke-width:1"/>'
             f'<polyline class="ps" points="{pts}" style="stroke-width:1.8"/>{dots}'
             f'<text class="pt h" x="10" y="{yc - 2}">dim {2 * i}</text><text class="sm" x="10" y="{yc + 14}">sin({wi:.3g}·t)</text></g>')
for t in range(0, 48, 8):
    p.append(f'<text class="sm" x="{xL + t * sx:.1f}" y="{34 + 3 * 46 + 36}" text-anchor="middle">{t}</text>')
p.append(f'<text class="sm" x="{xR}" y="{34 + 3 * 46 + 36}" text-anchor="end">position t</text>')
svg["waves"] = (720, 222, "".join(p))
out["waves"]["fig_omega"] = r([w32w[i] for i in (0, 2, 4, 6)], 4)
out["waves"]["fig_period"] = r([2 * np.pi / w32w[i] for i in (0, 2, 4, 6)], 1)

# --- dot: p_t . p_{t+k} against the offset k (d = 32)
cv = out["pe32"]["curve"]
p, xL, xR, yT, yB = [], 60, 700, 50, 186
X = lambda k: xL + (xR - xL) * k / 49
Y = lambda v: yB - (yB - yT) * v / 16
p.append(f'<line class="axis" x1="{xL}" y1="{yB}" x2="{xR}" y2="{yB}"/><line class="axis" x1="{xL}" y1="{yB}" x2="{xL}" y2="{yT - 4}"/>')
for v in (0, 4, 8, 12, 16):
    p.append(f'<text class="sm" x="{xL - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')
for k in range(0, 50, 10):
    p.append(f'<text class="sm" x="{X(k):.1f}" y="{yB + 16}" text-anchor="middle">{k}</text>')
p.append(f'<text class="sm" x="{xR}" y="{yB + 30}" text-anchor="end">offset k (how far apart the two positions are)</text>')
p.append(f'<text class="sm" x="22" y="{(yT + yB) / 2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(yT + yB) / 2:.1f})">p<tspan dy="3" style="font-size:.74em">t</tspan><tspan dy="-3"> · p</tspan><tspan dy="3" style="font-size:.74em">t+k</tspan></text>')
p.append('<g class="p-blue"><polyline class="ps" points="' + " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in enumerate(cv)) + '"/>'
         + "".join(f'<circle class="pd" cx="{X(k):.1f}" cy="{Y(v):.1f}" r="2.4"/>' for k, v in enumerate(cv)) + '</g>')
p.append(f'<g class="p-teal f"><circle class="pd" cx="{X(0):.1f}" cy="{Y(16):.1f}" r="5"/>'
         f'<line class="ps" x1="{X(0) + 4:.1f}" y1="{Y(16) - 4:.1f}" x2="{X(0) + 18:.1f}" y2="{yT - 30}" style="stroke-width:1.4"/>'
         f'<text class="pt h" x="{X(0) + 22:.1f}" y="{yT - 28}">k = 0: 16 = d/2, a vector with itself</text></g>')
p.append(f'<g class="p-maroon f"><circle class="pd" cx="{X(3):.1f}" cy="{Y(cv[3]):.1f}" r="5"/>'
         f'<line class="ps" x1="{X(3) + 4:.1f}" y1="{Y(cv[3]) - 4:.1f}" x2="{X(7) - 4:.1f}" y2="{yT - 8}" style="stroke-width:1.4"/>'
         f'<text class="pt h" x="{X(7):.1f}" y="{yT - 6}">k = 3: {cv[3]:.2f} for every t (p<tspan dy="3" style="font-size:.74em">10</tspan><tspan dy="-3">·p</tspan><tspan dy="3" style="font-size:.74em">13</tspan><tspan dy="-3"> = p</tspan><tspan dy="3" style="font-size:.74em">40</tspan><tspan dy="-3">·p</tspan><tspan dy="3" style="font-size:.74em">43</tspan><tspan dy="-3">)</tspan></text></g>')
svg["dot"] = (720, 222, "".join(p))
out["dot"] = {"min_k_0_49": round(min(cv), 3), "argmin": int(np.argmin(cv))}

# --- rotate: two (sin, cos) pairs as points on circles
p = []
for c, (cx, i, cls) in enumerate([(190, 0, "p-blue"), (500, 2, "p-gold")]):
    wi, R0, cy = w32w[i], 68, 104
    p.append(f'<g class="{cls}"><circle cx="{cx}" cy="{cy}" r="{R0}" style="fill:none;stroke:var(--line);stroke-width:1.2"/>'
             f'<line x1="{cx - R0 - 8}" y1="{cy}" x2="{cx + R0 + 8}" y2="{cy}" style="stroke:var(--line);stroke-width:1"/>'
             f'<line x1="{cx}" y1="{cy - R0 - 8}" x2="{cx}" y2="{cy + R0 + 8}" style="stroke:var(--line);stroke-width:1"/>'
             f'<text class="sm" x="{cx + R0 + 10}" y="{cy + 4}">sin</text><text class="sm" x="{cx - 6}" y="{cy - R0 + 30}" text-anchor="end">cos</text>')
    for t in range(7):
        a = wi * t
        px, py = cx + R0 * np.sin(a), cy - R0 * np.cos(a)
        p.append(f'<circle class="pd" cx="{px:.1f}" cy="{py:.1f}" r="4"/>')
        if i == 0 or t in (0, 6):
            lx, ly = cx + (R0 + 15) * np.sin(a), cy - (R0 + 15) * np.cos(a) + 4
            p.append(f'<text class="pt h" x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" style="font-size:12px">{t}</text>')
    # the turn from t = 2 to t = 5 (k = 3)
    a0, a1 = 2 * wi, 5 * wi
    Rr = R0 - 16
    large = 1 if (a1 - a0) > np.pi else 0
    p.append(f'<path class="ps f" d="M{cx + Rr * np.sin(a0):.1f},{cy - Rr * np.cos(a0):.1f} A{Rr},{Rr} 0 {large} 1 {cx + Rr * np.sin(a1):.1f},{cy - Rr * np.cos(a1):.1f}" style="stroke-width:2.4;marker-end:none"/>')
    p.append(f'<text class="pt h" x="{cx}" y="{cy + R0 + 30}" text-anchor="middle">pair {i}: ω = {wi:.3g}</text>'
             f'<text class="sm f" x="{cx}" y="{cy + R0 + 46}" text-anchor="middle">t = 2 → 5: turn by 3ω = {3 * wi:.2f} rad, for any start</text></g>')
svg["rotate"] = (720, 232, "".join(p))

# --- alibi: the bias added to the scores, slope 0.5
p, cs, gx, gy = [], 40, 120, 44
toks = ["I", "saw", "the", "cat", "sat", "down"]
p.append(f'<text class="sm" x="{gx + 3 * cs}" y="13" text-anchor="middle">key j (earlier tokens)</text>')
for j, w in enumerate(toks):
    p.append(f'<text class="sm" x="{gx + j * cs + cs / 2}" y="{gy - 2}" text-anchor="middle" dy="-6">{w}</text>')
    p.append(f'<text class="sm" x="{gx - 8}" y="{gy + j * cs + cs / 2 + 4}" text-anchor="end">{w}</text>')
for i in range(6):
    for j in range(6):
        x, y = gx + j * cs, gy + i * cs
        if j <= i:
            v = -0.5 * (i - j)
            op = 0.12 + 0.85 * (i - j) / 5
            p.append(f'<g class="p-rose"><rect class="pd" x="{x + 1}" y="{y + 1}" width="{cs - 2}" height="{cs - 2}" rx="4" style="opacity:{op:.2f}"/></g>'
                     f'<text class="ink" x="{x + cs / 2}" y="{y + cs / 2 + 5}" text-anchor="middle" style="font-size:12px">{"0" if v == 0 else f"{v:g}".replace("-", "−")}</text>')
        else:
            p.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cs - 2}" height="{cs - 2}" rx="4" style="fill:var(--sunk);stroke:none"/>')
p.append(f'<text class="sm" x="16" y="{gy + 3 * cs}" transform="rotate(-90 16 {gy + 3 * cs})" text-anchor="middle">query i</text>')
tx = gx + 6 * cs + 40
p.append(f'<g class="f"><text class="h" x="{tx}" y="60">score(i, j) = q<tspan dy="3" style="font-size:.74em">i</tspan><tspan dy="-3">·k</tspan><tspan dy="3" style="font-size:.74em">j</tspan><tspan dy="-3">/√d</tspan><tspan dy="3" style="font-size:.74em">k</tspan><tspan dy="-3"> − m·(i − j)</tspan></text>'
         f'<text class="ink" x="{tx}" y="88">one step back costs m = 0.5 here</text>'
         f'<text class="ink" x="{tx}" y="110">no position vectors at all</text>'
         f'<text class="ink" x="{tx}" y="132">each head has its own slope m</text>'
         f'<text class="sm" x="{tx}" y="160">gray: future tokens, masked in a decoder</text></g>')
svg["alibi"] = (720, 292, "".join(p))

out["svg"] = svg
json.dump(out, open("fig114.json", "w"), indent=None, separators=(",", ":"))

# ---------------------------------------------------------------- paste the figures into the section file
import os, re
SEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "site", "lectures", "ch11", "04-positional-encoding.html")
UNITS = {"order": "order", "bits": "binary", "waves": "waves", "dot": "dot", "rotate": "rotate", "alibi": "alibi"}
if os.path.exists(SEC):
    s = open(SEC).read()
    for key, uid in UNITS.items():
        w, h, body = svg[key]
        a = s.index(f'data-id="c11-s04-{uid}"'); b = s.index("</section>", a)
        unit = s[a:b]
        m = re.search(r'(<svg class="fig[^"]*" viewBox=")0 0 \d+ \d+(" [^>]*>)(.*?)(</svg>)', unit, re.S)
        unit = unit[:m.start()] + m.group(1) + f"0 0 {w} {h}" + m.group(2) + body + m.group(4) + unit[m.end():]
        s = s[:a] + unit + s[b:]
    open(SEC, "w").write(s)
show = {k: v for k, v in out.items() if k not in ("bits", "svg")}
show["pe32"] = {k: v for k, v in out["pe32"].items() if k != "curve"}
show["pe32"]["curve_first"] = out["pe32"]["curve"][:8]
print(json.dumps(show, indent=1))
