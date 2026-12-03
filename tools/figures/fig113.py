"""Section 11.3 (multi-head attention): every number used in the section, its figures and its widgets.
   Writes fig113.json:
     toy     three hand-built heads on "The animal didn't cross the street because it was too tired/wide":
             head 1 = the 11.2 head (same queries and keys: "it" -> "animal" 0.707), head 2 = the word before,
             head 3 = the word after. Each vector carries its position as a one-hot (the stand-in for 11.4).
             Values say which word was read (position one-hot), so a head's output is a mix of words.
             -> widget c11mha and the "it needs three things" figure
     blur    one head asked to do the work of heads 1 and 2 at once (queries and keys concatenated)
     ex      the worked example: T = 3, d = 4, h = 2, d_k = 2
     split   a seeded random layer, d = 12, T = 6, for h = 1, 2, 3, 4, 6, 12 -> widget c11split
     params  parameters of one attention layer for d = 768 and several h; real model shapes
     kv      key/value cache per token for multi-head, grouped-query and multi-query attention
     check   h = 1 reproduces 11.2; the reshape split equals separate per-head matrices
       cd tools/figures && uv run --with numpy python fig113.py"""
import json
import numpy as np

def softmax_rows(S):
    Z = S - S.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def attention(Q, K, V):
    A = softmax_rows(Q @ K.T / np.sqrt(Q.shape[1]))
    return A, A @ V

r = lambda a, n=3: np.round(np.asarray(a, dtype=float), n).tolist()
out = {}

# ---------------------------------------------------------------- the toy: three heads
WORDS = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too"]
T = 11
WQ1 = np.array([[0, 0], [0, 0], [1.5, 1.5], [1.5, -1.5]], float)    # 11.2 head
WK1 = np.array([[1.5, 0], [0, 1.5], [0, 0], [0, 0]], float)
WV112 = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], float)             # 11.2 values (animate, place)
S_POS = 15.0                                                           # strength of the position heads

def features(mood):
    C = np.zeros((T, 4))
    C[1, 0] = 1; C[5, 1] = 1; C[7, 2] = 1; C[7, 3] = mood; C[10, 3] = mood
    return C

P = np.eye(T)                                        # position one-hot (stand-in for 11.4)
SHIFT_PREV = np.zeros((T, T)); SHIFT_NEXT = np.zeros((T, T))
for t in range(T):
    SHIFT_PREV[t, max(t - 1, 0)] = S_POS             # the first word has no word before: it looks at itself
    SHIFT_NEXT[t, min(t + 1, T - 1)] = S_POS         # the last word has no word after: it looks at itself

def heads(mood):
    C = features(mood)
    X = np.hstack([C, P])                            # d = 4 + 11 = 15
    d = X.shape[1]
    # head 1: content only (the 11.2 head), d_k = 2
    WQ = np.zeros((d, 2)); WQ[:4] = WQ1
    WK = np.zeros((d, 2)); WK[:4] = WK1
    # heads 2 and 3: position only, d_k = 11
    WQp = np.zeros((d, T)); WQp[4:] = SHIFT_PREV
    WQn = np.zeros((d, T)); WQn[4:] = SHIFT_NEXT
    WKp = np.zeros((d, T)); WKp[4:] = np.eye(T)
    WV = np.zeros((d, T)); WV[4:] = np.eye(T)       # value = which word (position one-hot), d_v = 11
    res = []
    for Wq, Wk in ((WQ, WK), (WQp, WKp), (WQn, WKp)):
        A, H = attention(X @ Wq, X @ Wk, X @ WV)
        assert np.allclose(A.sum(1), 1)
        res.append({"A": r(A, 4), "H": r(H, 4)})
    return X, res

toy = {"S_pos": S_POS, "names": ["refers to", "word before", "word after"], "variants": {}}
for end, mood in (("tired", 1), ("wide", -1)):
    X, hs = heads(mood)
    toy["variants"][end] = {"words": WORDS + [end], "heads": hs}
out["toy"] = toy
At = [np.array(h["A"]) for h in toy["variants"]["tired"]["heads"]]
Aw = [np.array(h["A"]) for h in toy["variants"]["wide"]["heads"]]
IT = 7
out["toy_checks"] = {
    "it_h1_animal": round(At[0][IT, 1], 3), "it_h1_street_wide": round(Aw[0][IT, 5], 3),
    "it_h2_because": round(At[1][IT, 6], 3), "it_h3_was": round(At[2][IT, 8], 3),
    "it_h2_other": round(At[1][IT, 0], 3),
    "h2_first_self": round(At[1][0, 0], 3), "h3_last_self": round(At[2][10, 10], 3),
    "h2_same_both_endings": bool(np.allclose(At[1], Aw[1])), "h3_same_both_endings": bool(np.allclose(At[2], Aw[2]))}

# h = 1 reproduces 11.2: same weights, and with the 11.2 values the same outputs
C = features(1)
A112, H112 = attention(C @ WQ1, C @ WK1, C @ WV112)
out["check_112"] = {"same_A_as_head1": bool(np.allclose(A112, At[0], atol=1e-4)),
                    "it_out_11_2": r(H112[IT], 3)}

# ---------------------------------------------------------------- blur: one head for two jobs
# Queries and keys of heads 1 and 2 placed side by side (d_k = 2 + 11 = 13): the score of "it" on a word is the
# sum of the two heads' scores. One softmax, one weighted average.
def one_head(c1, c2, mood=1):
    C = features(mood)
    Q = np.hstack([c1 * (C @ WQ1), c2 * (P @ SHIFT_PREV)])
    K = np.hstack([C @ WK1, P])
    A, _ = attention(Q, K, P)
    return A[IT]
row_raw = one_head(1, 1)
# balanced: scale the content part up so that "animal" gets the same score as "because" (both 15)
s_an, s_be = 4.5, S_POS
row_bal = one_head(s_be / s_an, 1)
out["blur"] = {
    "two_heads": {"animal": round(At[0][IT, 1], 3), "because": round(At[1][IT, 6], 3)},
    "one_head": {"scores": {"animal": 4.5, "because": S_POS}, "dk": 13,
                 "animal": round(float(row_raw[1]), 3), "because": round(float(row_raw[6]), 3),
                 "each_other": round(float(row_raw[0]), 3), "row": r(row_raw, 3)},
    "balanced": {"score": S_POS, "animal": round(float(row_bal[1]), 3), "because": round(float(row_bal[6]), 3),
                 "each_other": round(float(row_bal[0]), 3), "row": r(row_bal, 3)}}

# ---------------------------------------------------------------- worked example: T = 3, d = 4, h = 2
Xe = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1]], float)   # animal, street, it
I4 = np.eye(4)
Qe = Xe @ I4; Ke = Xe @ I4; Ve = Xe @ I4                             # W_Q = W_K = W_V = I to keep it by hand
ex = {"tokens": ["animal", "street", "it"], "X": r(Xe), "heads": []}
outs = []
for k in range(2):
    sl = slice(2 * k, 2 * k + 2)
    S = Qe[:, sl] @ Ke[:, sl].T
    A, H = attention(Qe[:, sl], Ke[:, sl], Ve[:, sl])
    z = S[2] / np.sqrt(2); e = np.exp(z)
    ex["heads"].append({"Q": r(Qe[:, sl]), "K": r(Ke[:, sl]), "V": r(Ve[:, sl]), "S": r(S), "A": r(A, 3), "H": r(H, 3),
                        "it": {"scores": r(S[2]), "scaled": r(z, 3), "exp": r(e, 3), "sum": round(float(e.sum()), 3),
                               "w": r(e / e.sum(), 3), "out": r((e / e.sum()) @ Ve[:, sl], 3)}})
    outs.append(H)
Hc = np.hstack(outs)
ex["concat"] = r(Hc, 3)
ex["e_sqrt2"] = round(float(np.exp(1 / np.sqrt(2))), 3)
out["ex"] = ex

# ---------------------------------------------------------------- split: a seeded random layer
rng = np.random.default_rng(113)
d, Ts = 12, 6
Xs = np.round(rng.standard_normal((Ts, d)), 2)
Ws = [np.round(rng.standard_normal((d, d)) / np.sqrt(d) * 0.8, 2) for _ in range(3)]  # W_Q, W_K, W_V
Qs, Ks, Vs = (Xs @ W for W in Ws)
split = {"d": d, "T": Ts, "words": ["the", "cat", "sat", "on", "the", "mat"],
         "X": Xs.tolist(), "WQ": Ws[0].tolist(), "WK": Ws[1].tolist(), "WV": Ws[2].tolist(), "byh": {}}
for h in (1, 2, 3, 4, 6, 12):
    dk = d // h
    As = []
    for k in range(h):
        sl = slice(k * dk, (k + 1) * dk)
        A, _ = attention(Qs[:, sl], Ks[:, sl], Vs[:, sl])
        As.append(r(A, 4))
    split["byh"][str(h)] = {"dk": dk, "A": As, "weights": h * Ts * Ts, "madds": h * Ts * Ts * dk}
out["split"] = split
out["split_params"] = {"weights": 4 * d * d, "biases": 4 * d}

# the reshape trick: one big projection, cut into h column blocks, equals h separate small projections
Xr = rng.standard_normal((7, 16)); WQr = rng.standard_normal((16, 16))
h_ = 4; Qbig = Xr @ WQr
Qheads = Qbig.reshape(7, h_, 4).transpose(1, 0, 2)
Qsep = np.stack([Xr @ WQr[:, 4 * k:4 * k + 4] for k in range(h_)])
out["check_reshape"] = bool(np.allclose(Qheads, Qsep))

# ---------------------------------------------------------------- parameters
D = 768
out["params"] = [{"h": h, "dk": D // h, "weights": 4 * D * D, "biases": 4 * D} for h in (1, 2, 4, 8, 12)]
MODELS = [("BERT-base", 768, 12, 12, 110e6), ("GPT-2 small", 768, 12, 12, None), ("GPT-3 175B", 12288, 96, 96, 175e9)]
out["models"] = [{"name": n, "d": dd, "h": hh, "dk": dd // hh, "layers": L, "attn_per_layer": 4 * dd * dd,
                  "attn_all": 4 * dd * dd * L, "share": (round(4 * dd * dd * L / tot, 3) if tot else None)}
                 for n, dd, hh, L, tot in MODELS]
out["cost"] = {"T": 1000, "d": D, "score_madds": 1000 * 1000 * D,
               "weights_h1": 1000 * 1000, "weights_h12": 12 * 1000 * 1000}

# ---------------------------------------------------------------- key/value cache (an unnamed large model shape)
L_, Hq, dh, ctx = 80, 64, 128, 4096
kv = []
for name, g in (("multi-head", 64), ("grouped-query, 8 groups", 8), ("multi-query", 1)):
    per_tok = 2 * L_ * g * dh * 2            # K and V, every layer, g key/value heads, 16-bit numbers
    kv.append({"name": name, "kv_heads": g, "bytes_per_token": per_tok, "MB_per_token": round(per_tok / 1e6, 3),
               "GB_context": round(per_tok * ctx / 1e9, 2)})
out["kv"] = {"layers": L_, "q_heads": Hq, "head_dim": dh, "context": ctx, "rows": kv}

# ---------------------------------------------------------------- the "it" figure: three heads, three arcs
def it_svg(variant):
    words = toy["variants"][variant]["words"]
    hs = [np.array(h["A"]) for h in toy["variants"][variant]["heads"]]
    W = 760
    widths = [max(34, 9.2 * len(w) + 14) for w in words]
    tot = sum(widths) + 6 * (len(words) - 1); x0 = (W - tot) / 2
    xs, x = [], x0
    for w in widths: xs.append(x + w / 2); x += w + 6
    y = 128; parts = []
    targets = [(1, "p-blue", -1), (6, "p-teal", 1), (8, "p-gold", 1)]
    for k, (j, cls, side) in enumerate(targets):
        wgt = hs[k][IT, j]; x1, x2 = xs[IT], xs[j]
        hgt = 26 + 0.16 * abs(x2 - x1) + 18 * k if side < 0 else 40
        # labels: head 1 above its long arc, head 2 to the left of its arc, head 3 to the right of its arc
        lx, ly, anc = {0: ((x1 + x2) / 2, y - 22 - 0.75 * hgt, "middle"),
                       1: (x2 - 12, y - 16 - 0.75 * hgt, "end"),
                       2: (x2 + 12, y - 16 - 0.75 * hgt, "start")}[k]
        parts.append(f'<g class="{cls} f"><path class="ps" d="M{x1:.1f},{y - 16} C{x1:.1f},{y - 16 - hgt:.1f} {x2:.1f},{y - 16 - hgt:.1f} {x2:.1f},{y - 16}" '
                     f'style="fill:none;stroke-width:{1 + 6 * wgt:.1f}"/>'
                     f'<text class="pt h" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}">head {k + 1}: {wgt:.2f}</text></g>')
    for j, (wd, w) in enumerate(zip(widths, words)):
        cls = {IT: "p-maroon", 1: "p-blue", 6: "p-teal", 8: "p-gold"}.get(j)
        box = f'<rect class="pf" x="{xs[j] - wd / 2:.1f}" y="{y - 14}" width="{wd:.1f}" height="28" rx="6"/>'
        parts.append(f'<g class="{cls or "p-slate"}">{box}</g>')
        parts.append(f'<text class="{"h" if cls else "ink"}" x="{xs[j]:.1f}" y="{y + 5}" text-anchor="middle">{w}</text>')
    return ''.join(parts)
out["svg"] = {"it3": it_svg("tired")}

json.dump(out, open("fig113.json", "w"), indent=None, separators=(",", ":"))
show = {k: out[k] for k in ("toy_checks", "check_112", "blur", "params", "models", "cost", "kv", "check_reshape", "split_params")}
print(json.dumps(show, indent=1))
print("ex heads it:", [h["it"] for h in ex["heads"]], "concat it:", ex["concat"][2], "e^(1/sqrt2)", ex["e_sqrt2"])
for h, v in split["byh"].items(): print("h", h, "dk", v["dk"], "weights", v["weights"], "madds", v["madds"])
