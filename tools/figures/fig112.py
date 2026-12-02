"""Section 11.2 (self-attention): every number used in the section, its figures and its widgets.
   Writes fig112.json:
     toy    a hand-built one-head attention layer on "The animal didn't cross the street because it was too tired/wide"
            (features, W_Q, W_K, W_V, Q, K, V, scores, A, H for both endings) -> widget c11attn and the "it" figure
     ex     the worked example (three tokens, d_k = 2)
     scale  why divide by sqrt(d_k): one seeded query and eight keys for d_k = 1 ... 512, raw and scaled softmax
            -> widget c11scale; plus the measured spread of q.k over 20,000 random pairs per d_k
     cost   number of attention scores T^2 and their memory in 16-bit numbers for a few context lengths
     ngram  number of possible two-word contexts for a trigram model with GPT-2's vocabulary
     perm   check that shuffling the tokens only shuffles the outputs (no sense of order)
     svg    the "it" figure (two endings) as SVG strings for the section file
       cd tools/figures && uv run --with numpy python fig112.py"""
import json
import numpy as np

def softmax_rows(S):
    Z = S - S.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def attention(Q, K, V):
    dk = Q.shape[1]
    S = Q @ K.T
    A = softmax_rows(S / np.sqrt(dk))
    return S, A, A @ V

r = lambda a, n=3: np.round(np.asarray(a, dtype=float), n).tolist()
out = {}

# ---------------------------------------------------------------- the toy layer
# Features (d = 4): animate noun, place noun, pronoun, "mood" of the ending (+1 tired, -1 wide).
# Assumption stated in the text: earlier layers have already mixed the ending into the vector of "it".
WORDS = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", None]
FEAT = ["animate", "place", "pronoun", "ending"]
a, b, c = 1.5, 1.5, 1.5
WQ = np.array([[0, 0], [0, 0], [a, a], [b, -b]], float)     # a pronoun asks for (animate + place); the ending tilts it
WK = np.array([[c, 0], [0, c], [0, 0], [0, 0]], float)      # keys advertise "animate" and "place"
WV = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], float)      # values carry "animate" and "place"
toy = {"features": FEAT, "WQ": r(WQ), "WK": r(WK), "WV": r(WV), "dk": 2, "variants": {}}
for end, mood in (("tired", 1), ("wide", -1)):
    words = WORDS[:-1] + [end]
    X = np.zeros((len(words), 4))
    X[1, 0] = 1                     # animal
    X[5, 1] = 1                     # street
    X[7, 2] = 1; X[7, 3] = mood     # it (ending already mixed in)
    X[10, 3] = mood                 # tired / wide
    Q, K, V = X @ WQ, X @ WK, X @ WV
    S, A, H = attention(Q, K, V)
    toy["variants"][end] = {"words": words, "X": r(X), "Q": r(Q), "K": r(K), "V": r(V),
                            "S": r(S), "Sscaled": r(S / np.sqrt(2)), "A": r(A, 4), "H": r(H, 4)}
    assert np.allclose(A.sum(1), 1)
out["toy"] = toy
At, Aw = np.array(toy["variants"]["tired"]["A"]), np.array(toy["variants"]["wide"]["A"])
out["toy_checks"] = {
    "it_to_animal_tired": round(At[7, 1], 3), "it_to_street_tired": round(At[7, 5], 3),
    "it_to_animal_wide": round(Aw[7, 1], 3), "it_to_street_wide": round(Aw[7, 5], 3),
    "it_to_each_other_tired": round(At[7, 0], 3),
    "tired_to_animal": round(At[10, 1], 3), "tired_to_street": round(At[10, 5], 3),
    "uniform_row": round(1 / 11, 3),
    "H_it_tired": r(np.array(toy["variants"]["tired"]["H"])[7], 3),
    "H_it_wide": r(np.array(toy["variants"]["wide"]["H"])[7], 3)}

# ---------------------------------------------------------------- worked example (T = 3, d_k = 2)
# tokens: animal, street, it. Q, K, V given directly (the projections are already applied).
Qe = np.array([[1, 0], [0, 1], [2, 0]], float)
Ke = np.array([[2, 0], [0, 2], [1, 1]], float)
Ve = np.array([[1, 0], [0, 1], [0.5, 0.5]], float)
Se, Ae, He = attention(Qe, Ke, Ve)
row = 2
s_it = Se[row]; z_it = s_it / np.sqrt(2); e_it = np.exp(z_it)
out["ex"] = {"tokens": ["animal", "street", "it"], "Q": r(Qe), "K": r(Ke), "V": r(Ve),
             "S": r(Se), "Sscaled": r(Se / np.sqrt(2), 3), "A": r(Ae, 3), "H": r(He, 3),
             "it": {"scores": r(s_it), "scaled": r(z_it, 3), "exp": r(e_it, 3), "sum": round(float(e_it.sum()), 3),
                    "weights": r(e_it / e_it.sum(), 3), "out": r((e_it / e_it.sum()) @ Ve, 3)},
             "rowsums": r(Ae.sum(1), 6)}

# ---------------------------------------------------------------- why sqrt(d_k)
# The widget shows eight scores z_i * sqrt(d_k): z drawn once (seeded), stretched by the typical spread of a
# dot product of two random d_k-vectors (measured below). "avg_max" averages the largest softmax weight
# over 2,000 random sets of eight keys, so the trend does not depend on one draw.
rng = np.random.default_rng(112)
DKS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
z = np.sort(rng.standard_normal(8))[::-1]
def sm(v): e = np.exp(v - v.max()); return e / e.sum()
scale = []
for dk in DKS:
    s = z * np.sqrt(dk)
    qs = rng.standard_normal((20000, dk)); ks = rng.standard_normal((20000, dk))
    spread = float(np.std((qs * ks).sum(1)))
    mr, ms = [], []
    for _ in range(2000):
        q = rng.standard_normal(dk); Kk = rng.standard_normal((8, dk)); d = Kk @ q
        mr.append(sm(d).max()); ms.append(sm(d / np.sqrt(dk)).max())
    scale.append({"dk": dk, "scores": r(s, 3), "p_raw": r(sm(s), 4), "p_scaled": r(sm(z), 4),
                  "max_raw": round(float(sm(s).max()), 3), "max_scaled": round(float(sm(z).max()), 3),
                  "avg_max_raw": round(float(np.mean(mr)), 3), "avg_max_scaled": round(float(np.mean(ms)), 3),
                  "spread": round(spread, 2), "sqrt_dk": round(float(np.sqrt(dk)), 2)})
out["scale"] = scale
out["scale_z"] = r(z, 3)

# ---------------------------------------------------------------- cost of T x T
cost = []
for T in (1_000, 8_000, 128_000):
    n = T * T
    cost.append({"T": T, "scores": n, "bytes16": 2 * n, "GB16": round(2 * n / 1e9, 3)})
out["cost"] = cost

# ---------------------------------------------------------------- n-gram contexts
V2 = 50_257
out["ngram"] = {"V": V2, "contexts_trigram": V2 ** 2, "contexts_4gram": V2 ** 3}

# ---------------------------------------------------------------- order blindness
Xt = np.array(toy["variants"]["tired"]["X"])
perm = np.random.default_rng(7).permutation(len(Xt))
_, _, H1 = attention(Xt @ WQ, Xt @ WK, Xt @ WV)
_, _, H2 = attention(Xt[perm] @ WQ, Xt[perm] @ WK, Xt[perm] @ WV)
out["perm"] = {"perm": perm.tolist(), "same_after_unshuffle": bool(np.allclose(H2, H1[perm]))}

# ---------------------------------------------------------------- the "it" figure (SVG)
def it_svg(variant, cls):
    v = toy["variants"][variant]; A = np.array(v["A"]); words = v["words"]
    W, x0, gap = 760, 22, 0
    widths = [max(34, 9.2 * len(w) + 14) for w in words]
    tot = sum(widths) + 6 * (len(words) - 1); x0 = (W - tot) / 2
    xs, x = [], x0
    for w in widths: xs.append(x + w / 2); x += w + 6
    y = 120; parts = []
    it = 7
    for j in range(len(words)):
        if j == it: continue
        wgt = A[it, j]
        x1, x2 = xs[it], xs[j]; h = 18 + 0.11 * abs(x2 - x1)
        op = 0.18 + 0.82 * min(1, wgt / 0.7)
        parts.append(f'<path class="ps" d="M{x1:.1f},{y - 16} C{x1:.1f},{y - 16 - h:.1f} {x2:.1f},{y - 16 - h:.1f} {x2:.1f},{y - 16}" '
                     f'style="fill:none;stroke-width:{1 + 9 * wgt:.1f};opacity:{op:.2f}"/>')
    for j, (wd, w) in enumerate(zip(widths, words)):
        hi = j in (it, 1 if variant == "tired" else 5)
        box = f'<rect class="pf" x="{xs[j] - wd / 2:.1f}" y="{y - 14}" width="{wd:.1f}" height="28" rx="6"/>'
        parts.append(box if hi else f'<g class="p-slate">{box}</g>')
        parts.append(f'<text class="{"h" if hi else "ink"}" x="{xs[j]:.1f}" y="{y + 5}" text-anchor="middle">{w}</text>')
        if j != it:
            parts.append(f'<text class="sm" x="{xs[j]:.1f}" y="{y + 32}" text-anchor="middle">{A[it, j]:.2f}</text>')
    return f'<g class="{cls}">' + ''.join(parts) + '</g>'
out["svg"] = {"tired": it_svg("tired", "p-blue"), "wide": it_svg("wide", "p-orange")}

json.dump(out, open("fig112.json", "w"), indent=None, separators=(",", ":"))
print(json.dumps({k: out[k] for k in ("toy_checks", "ex", "cost", "ngram", "perm")}, indent=1))
for s in scale: print(s["dk"], s["spread"], s["sqrt_dk"], s["max_raw"], s["max_scaled"], s["avg_max_raw"], s["avg_max_scaled"])
print("z", out["scale_z"])
