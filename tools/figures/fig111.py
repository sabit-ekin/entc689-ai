"""Section 11.1: toy word embeddings computed from a tiny synthetic corpus, for the c11embed widget.
   Corpus from templates -> co-occurrence counts (window 2) -> PPMI -> truncated SVD (d = 24 dims).
   Writes fig111.json: words, groups, 24-d unit vectors, 2-D map (t-SNE of the 24-d vectors, seeded), and checks.
       cd tools/figures && uv run --with numpy python fig111.py"""
import json, itertools
import numpy as np

G = {
    'royal':  ['king', 'queen', 'prince', 'princess'],
    'people': ['man', 'woman', 'boy', 'girl'],
    'animal': ['cat', 'dog', 'horse', 'cow'],
    'color':  ['red', 'blue', 'green', 'yellow'],
    'number': ['one', 'two', 'three', 'four'],
    'food':   ['bread', 'apple', 'rice', 'soup'],
}
MALE = {'king', 'prince', 'man', 'boy'}
YOUNG = {'prince', 'princess', 'boy', 'girl'}
OWN = {  # a few contexts that belong to one word only, so words in a group differ
    'cat': ['meows', 'purrs'], 'dog': ['barks', 'fetches'], 'horse': ['gallops', 'saddle'], 'cow': ['moos', 'milk'],
    'red': ['tomato', 'cherry'], 'blue': ['sky', 'ocean'], 'green': ['grass', 'leaf'], 'yellow': ['sun', 'lemon'],
    'one': ['first', 'single'], 'two': ['second', 'pair'], 'three': ['third', 'triple'], 'four': ['fourth', 'quad'],
    'bread': ['bakery', 'toast'], 'apple': ['orchard', 'pie'], 'rice': ['bowl', 'grain'], 'soup': ['spoon', 'hot'],
}
rng = np.random.default_rng(11)
sents = []
def add(*w): sents.append(list(w))
def rep(): return int(rng.integers(2, 5))      # each template 2 to 4 times, so counts are not all equal
for w in G['royal'] + G['people']:
    he, his = ('he', 'his') if w in MALE else ('she', 'her')
    for _ in range(rep()): add('the', w, 'said', he, 'was', 'tired')
    for _ in range(rep()): add('the', w, 'and', his, 'friend')
    for _ in range(rep()): add(he, 'is', 'the', w)
    for _ in range(rep()): add('the', w, 'lost', his, 'hat')
    age = 'young' if w in YOUNG else 'old'
    for _ in range(rep()): add('the', age, w, 'smiled')
    for _ in range(rep()): add('the', w, 'is', age)
    if w in G['royal']:
        for _ in range(rep()): add('the', w, 'rules', 'the', 'kingdom')
        for _ in range(rep()): add('the', w, 'wears', 'a', 'crown')
    else:
        for _ in range(rep()): add('the', w, 'walks', 'to', 'town')
        for _ in range(rep()): add('the', w, 'works', 'in', 'the', 'field')
for w in G['animal']:
    for _ in range(rep()): add('the', w, 'eats', 'grass')
    for _ in range(rep()): add('a', 'small', w, 'sleeps')
    for c in OWN[w]:
        for _ in range(rep()): add('the', w, c)
for w in G['color']:
    for _ in range(rep()): add('the', 'car', 'is', w)
    for _ in range(rep()): add('a', w, 'shirt')
    for c in OWN[w]:
        for _ in range(rep()): add('the', c, 'is', w)
for w in G['number']:
    for _ in range(rep()): add('i', 'have', w, 'apples')
    for _ in range(rep()): add('count', 'to', w)
    for c in OWN[w]:
        for _ in range(rep()): add(w, 'is', c)
for w in G['food']:
    for _ in range(rep()): add('we', 'eat', w, 'for', 'lunch')
    for _ in range(rep()): add('cook', 'the', w)
    for c in OWN[w]:
        for _ in range(rep()): add('the', w, c)
targets = [w for g in G.values() for w in g]
vocab = sorted({w for s in sents for w in s})
ix = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for s in sents:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i: C[ix[w], ix[s[j]]] += 1
tot = C.sum(); pw = C.sum(1, keepdims=True) / tot; pc = C.sum(0, keepdims=True) / tot
with np.errstate(divide='ignore'):
    P = np.maximum(np.log((C / tot) / (pw * pc)), 0)
P[~np.isfinite(P)] = 0
U, S, Vt = np.linalg.svd(P, full_matrices=False)
d = 24
E = U[:, :d] * np.sqrt(S[:d])
T = np.array([E[ix[w]] for w in targets]); T /= np.linalg.norm(T, axis=1, keepdims=True)
def tsne(X, perp=5.0, iters=1500, seed=0):
    """Plain t-SNE (van der Maaten and Hinton, 2008) on cosine distances; small and deterministic."""
    n = len(X); D = np.maximum(1 - X @ X.T, 0); P = np.zeros((n, n))
    for i in range(n):
        lo, hi = 1e-3, 1e4
        for _ in range(60):
            b = (lo * hi) ** .5; p = np.exp(-D[i] * b); p[i] = 0; p /= p.sum()
            H = -np.sum(p[p > 0] * np.log(p[p > 0]))
            if H > np.log(perp): lo = b
            else: hi = b
        P[i] = p
    P = (P + P.T) / (2 * n); P = np.maximum(P, 1e-12)
    rng = np.random.default_rng(seed); Y = rng.normal(0, 1e-2, (n, 2)); V = np.zeros_like(Y)
    for it in range(iters):
        ex = 4 if it < 200 else 1
        num = 1 / (1 + ((Y[:, None] - Y[None]) ** 2).sum(-1)); np.fill_diagonal(num, 0); Q = np.maximum(num / num.sum(), 1e-12)
        g = 4 * (((ex * P - Q) * num)[:, :, None] * (Y[:, None] - Y[None])).sum(1)
        V = (0.5 if it < 250 else 0.8) * V - 50 * g; Y += V
    return Y
M = tsne(T)
M = (M - M.min(0)) / (M.max(0) - M.min(0))
# Readability: clusters are tight compared with the gaps between them, so labels overlap. Spread each cluster
# about its own center to the same radius (directions within a cluster are kept; the widget caption says so).
grp = [k for k, g in G.items() for _ in g]
cent = {k: M[[i for i, x in enumerate(grp) if x == k]].mean(0) for k in G}
radk = {k: max(np.linalg.norm(M[i] - cent[k]) for i in range(len(grp)) if grp[i] == k) for k in G}
SPREAD = {k: round(0.15 / radk[k], 2) for k in G}
M = np.array([cent[grp[i]] + SPREAD[grp[i]] * (M[i] - cent[grp[i]]) for i in range(len(grp))])
M = (M - M.min(0)) / (M.max(0) - M.min(0))
cos = T @ T.T
def nn(v, excl):
    v = v / np.linalg.norm(v); sc = T @ v
    order = [i for i in np.argsort(-sc) if targets[i] not in excl]
    return [(targets[i], round(float(sc[i]), 3)) for i in order[:3]]
t = {w: T[i] for i, w in enumerate(targets)}
checks = {
    'cluster_spread_factor': SPREAD,
    'cos_cat_dog': round(float(t['cat'] @ t['dog']), 3), 'cos_cat_red': round(float(t['cat'] @ t['red']), 3),
    'king-man+woman': nn(t['king'] - t['man'] + t['woman'], {'king', 'man', 'woman'}),
    'prince-boy+girl': nn(t['prince'] - t['boy'] + t['girl'], {'prince', 'boy', 'girl'}),
    'n_sentences': len(sents), 'n_vocab': len(vocab), 'n_tokens': sum(map(len, sents)),
}
out = {'words': targets, 'groups': [k for k, g in G.items() for _ in g], 'vec': np.round(T, 4).tolist(),
       'xy': np.round(M, 4).tolist(), 'checks': checks}
json.dump(out, open('fig111.json', 'w'))
print(json.dumps(checks, indent=1))
for k, g in G.items(): print(k, [tuple(np.round(M[targets.index(w)], 2)) for w in g])
