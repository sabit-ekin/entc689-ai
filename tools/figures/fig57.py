"""Section 5.7 (t-SNE and UMAP): computed figures.
    cd tools/figures && node sim57.js && uv run --with numpy --with scikit-learn==1.6.1 --with umap-learn==0.6.0 python fig57.py && python3 layout57.py && python3 secmaps.py ch05
Writes fig57.json (one SVG string per figure, plus _num with every number the section quotes).
Every embedding is seeded (random_state=0) and cached in the system temp folder, keyed by its settings, so a label
change does not rerun t-SNE or UMAP; delete the cache file to recompute from scratch. Numbers taken from embeddings are
neighborhood shares and accuracies, rounded, never coordinates.
Data: a rolled-up sheet in 3-D (the 'Swiss roll'), three small groups in 5-D for the t-SNE steps, and the 8x8 digit
images of scikit-learn (digits 0 to 7, so each digit gets its own palette color)."""
import json, math, os, pickle, tempfile, time
import numpy as np
from svgkit import f, arrow, text
from fig51 import svg, Map

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}
PAL8 = ['p-blue', 'p-orange', 'p-teal', 'p-purple', 'p-gold', 'p-green', 'p-rose', 'p-slate']
SEQ6 = ['p-blue', 'p-teal', 'p-green', 'p-gold', 'p-orange', 'p-rose']          # position along the sheet
def bold(x, y, s, cls='sm', anchor=None): return text(x, y, s, cls, anchor, ' style="font-weight:700"')
def halo(x, y, s, cls='sm', anchor=None, b=False):
    return text(x, y, s, cls, anchor, ' style="paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round' + (';font-weight:700' if b else '') + '"')
def frame(x, y, w, h): return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="8" style="fill:none;stroke:var(--line);stroke-width:1"/>'
def dots(M, Y, lab, pal, r=2.2, ring=False):
    o = ''
    for k in sorted(set(lab.tolist())):
        P = Y[lab == k]
        if ring:
            o += f'<g class="{pal[k]}">' + ''.join(f'<circle class="ps" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r}" style="fill:var(--surface);stroke-width:1.3"/>' for p in P) + '</g>'
        else:   # one round-capped path per color: each point is a zero-length segment, about a quarter of the markup of circles
            o += f'<g class="{pal[k]}"><path class="ps" d="' + ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in P) + f'" style="stroke-width:{f(2 * r)};stroke-linecap:round;fill:none"/></g>'
    return o
def fitbox(Y, x0, y0, w, h, pad=6):
    lo, hi = Y.min(0), Y.max(0); return Map([lo[0], hi[0], lo[1], hi[1]], x0, y0, w, h, pad=pad)
def knn_idx(X, k):
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1); np.fill_diagonal(D, np.inf); return np.argsort(D, 1)[:, :k]
def kept(X, Y, k=10):
    a, b = knn_idx(X, k), knn_idx(Y, k); return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))]))
def pca2(X):
    Xc = X - X.mean(0); lam, V = np.linalg.eigh(Xc.T @ Xc); o = np.argsort(lam)[::-1]
    return Xc @ V[:, o[:2]], float(lam[o[:2]].sum() / lam.sum())

# ------------------------------------------------------------------ cache for t-SNE and UMAP runs
CACHE = os.path.join(tempfile.gettempdir(), 'entc689_fig57_cache.pkl')
cache = pickle.load(open(CACHE, 'rb')) if os.path.exists(CACHE) else {}
def cached(key, fn):
    if key not in cache:
        t0 = time.time(); cache[key] = fn(); print(f'  computed {key[0]} in {time.time() - t0:.1f} s')
        pickle.dump(cache, open(CACHE, 'wb'))
    return cache[key]
def tsne(X, perp, tag):
    from sklearn.manifold import TSNE
    return cached(('tsne', tag, perp), lambda: TSNE(n_components=2, perplexity=perp, init='pca', learning_rate='auto', random_state=0).fit_transform(X))
def umap_fit(X, nn, md, tag, keep=False):
    def go():
        import umap
        r = umap.UMAP(n_neighbors=nn, min_dist=md, random_state=0, compatibility_layout=True).fit(X)
        return (r.embedding_, r) if keep else r.embedding_
    return cached(('umap', tag, nn, md, keep), go)

# ------------------------------------------------------------------ data
def roll(n, seed, hmax=40.0, sc=1.0):
    r = np.random.default_rng(seed); u = r.random(n); t = 1.5 * np.pi + 3 * np.pi * u
    X = np.c_[sc * t * np.cos(t), hmax * r.random(n), sc * t * np.sin(t)]
    return X, t, np.minimum((u * 6).astype(int), 5)
from sklearn.datasets import load_digits
DX, DY = load_digits(return_X_y=True); m8 = DY < 8; DX, DY = DX[m8].astype(float), DY[m8]
NUM['digits'] = dict(n_all=int(len(DX)))
sub = np.sort(np.random.default_rng(0).choice(len(DX), 600, replace=False)); SX, SY = DX[sub], DY[sub]
def legend8(x, y, step=34):
    o = ''
    for k in range(8):
        o += f'<g class="{PAL8[k]}"><circle class="pd" cx="{f(x + k * step)}" cy="{f(y - 4)}" r="4.5"/></g>' + text(x + k * step + 8, y, str(k), 'sm')
    return o

# ================================================================== 1. curved: a rolled sheet; PCA shadow vs UMAP
def curved():
    W, H = 640, 262; g = ''
    # (a) side view of the roll with A and B on neighboring layers
    T = np.linspace(1.5 * np.pi, 4.5 * np.pi, 400); sp = np.c_[T * np.cos(T), T * np.sin(T)]
    Ma = Map([-15, 15, -15, 15], 4, 34, 196, 196)
    g += bold(102, 18, 'side view of the roll', 'sm', 'middle')
    g += '<path class="curve" d="M' + ' L'.join(f'{f(Ma.X(a))},{f(Ma.Y(b))}' for a, b in sp) + '" style="fill:none"/>'
    tA, tB = 2 * np.pi, 4 * np.pi
    F = lambda t: 0.5 * (t * math.sqrt(1 + t * t) + math.asinh(t))
    arc, straight = F(tB) - F(tA), tB - tA
    NUM['curved'] = dict(arc=arc, straight=straight, ratio=arc / straight)
    TT = np.linspace(tA, tB, 200)
    g += '<g class="p-rose"><path class="ps" d="M' + ' L'.join(f'{f(Ma.X(t * math.cos(t)))},{f(Ma.Y(t * math.sin(t)))}' for t in TT) + '" style="fill:none;stroke-width:3.2;opacity:.85"/></g>'
    A, B = (Ma.X(tA), Ma.Y(0)), (Ma.X(tB), Ma.Y(0))
    g += f'<g class="p-blue"><line class="ps" x1="{f(A[0])}" y1="{f(A[1])}" x2="{f(B[0])}" y2="{f(B[1])}" style="stroke-width:3;stroke-dasharray:5 4"/></g>'
    g += f'<circle cx="{f(A[0])}" cy="{f(A[1])}" r="5" style="fill:var(--ink)"/><circle cx="{f(B[0])}" cy="{f(B[1])}" r="5" style="fill:var(--ink)"/>'
    g += halo(A[0] - 4, A[1] - 9, 'A', 'sm', 'end', True) + halo(B[0] + 2, B[1] - 9, 'B', 'sm', None, True)
    g += f'<g class="p-blue">' + halo(102, 238, f'straight: {straight:.1f}', 'sm pt', 'middle', True) + '</g>'
    g += f'<g class="p-rose">' + halo(102, 254, f'along the sheet: {arc:.1f}', 'sm pt', 'middle', True) + '</g>'
    # (b) PCA and (c) UMAP of the 3-D roll, colored by position along the sheet
    X, t, b6 = roll(1000, 2, 20.0, 0.6)
    Zp, evr = pca2(X)
    Zu = umap_fit(X, 15, 0.1, 'roll1000h20s06')
    kp, ku = kept(X, Zp), kept(X, Zu)
    Zc = Zu - Zu.mean(0); s1 = Zc @ np.linalg.svd(Zc, full_matrices=False)[2][0]
    order = abs(float(np.corrcoef(s1, t)[0, 1]))          # does the strip run along the sheet?
    NUM['curved'].update(n=1000, evr=evr, kept_pca=kp, kept_umap=ku, order=order)
    for x0, Z, title, kk in ((216, Zp, 'PCA: a flat shadow', kp), (432, Zu, 'UMAP: unrolled', ku)):
        g += bold(x0 + 102, 18, title, 'sm', 'middle') + frame(x0, 28, 204, 196)
        g += dots(fitbox(Z, x0 + 2, 30, 200, 192), Z, b6, SEQ6, 1.7)
        g += halo(x0 + 102, 242, f'neighbors kept: {100 * kk:.0f}%', 'sm', 'middle', True)
    # color key
    for k in range(6):
        g += f'<g class="{SEQ6[k]}"><rect class="pd" x="{f(330 + k * 30)}" y="{250}" width="30" height="8"/></g>'
    g += text(326, 258, 'along the sheet:', 'sm', 'end') + text(512, 258, 'start → end', 'sm')
    OUT['curved'] = svg((W, H), f'Three panels. Left: a rolled sheet seen from the side; A and B lie on neighboring layers, {straight:.1f} apart in a straight line but {arc:.1f} apart along the sheet. Middle: the PCA projection of 1,000 points on the roll in 3-D, colored by position along the sheet; the colors overlap and {100 * kp:.0f} percent of each point\'s 10 nearest neighbors stay neighbors. Right: UMAP of the same points; the colors run in order along an unrolled strip and {100 * ku:.0f} percent of the neighbors are kept.', g)

# ================================================================== 2. t-SNE in four steps, computed on three small groups
def tsne_numpy(X, perp, iters=300, exag_it=60, exag=4.0, lr=40.0, seed=0):
    n = len(X); D = ((X[:, None] - X[None]) ** 2).sum(-1); cond = np.zeros((n, n))
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0; d = np.delete(D[i], i)
        for _ in range(100):
            p = np.exp(-beta * (d - d.min())); s = p.sum(); H = math.log(s) + beta * float((d - d.min()) @ p) / s
            if abs(H - math.log(perp)) < 1e-6: break
            if H > math.log(perp): lo = beta; beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else: hi = beta; beta = (beta + lo) / 2
        cond[i, np.arange(n) != i] = p / s
    P = np.maximum((cond + cond.T) / (2 * n), 1e-12)
    r = np.random.default_rng(seed); Y = 1e-2 * r.normal(size=(n, 2)); Y0 = Y.copy()
    vel, gain, hist = np.zeros_like(Y), np.ones_like(Y), []
    for it in range(iters):
        d2 = ((Y[:, None] - Y[None]) ** 2).sum(-1); num = 1 / (1 + d2); np.fill_diagonal(num, 0); Q = np.maximum(num / num.sum(), 1e-12)
        ex = exag if it < exag_it else 1.0
        off = ~np.eye(n, dtype=bool); hist.append(float((P[off] * np.log(P[off] / Q[off])).sum()))
        Gm = 4 * (ex * P - Q) * num; np.fill_diagonal(Gm, 0)
        grad = (Gm[:, :, None] * (Y[:, None] - Y[None])).sum(1)
        mom = 0.5 if it < exag_it else 0.8
        gain = np.maximum(0.01, np.where(np.sign(grad) == np.sign(vel), gain * 0.8, gain + 0.2))
        vel = mom * vel - lr * gain * grad; Y = Y + vel; Y -= Y.mean(0)
    return P, Y0, Y, hist, cond
def pill(x, y, w, cls, l1, l2):          # a two-line step title, the step names of deck slides 110 and 118
    return (f'<g class="{cls}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="36" rx="12" style="stroke-width:1.4"/>'
            + text(x + w / 2, y + 15, l1, 'sm pt', 'middle', ' style="font-weight:700"') + text(x + w / 2, y + 29, l2, 'sm pt', 'middle', ' style="font-weight:700"') + '</g>')
def steps():
    W, H = 640, 214; g = ''
    r = np.random.default_rng(5); n_g = 12; lab = np.repeat(np.arange(3), n_g)
    C = np.zeros((3, 5)); C[1, 0] = 6; C[2, 1] = 6
    X = C[lab] + r.normal(size=(3 * n_g, 5))
    P, Y0, Y, hist, cond = tsne_numpy(X, 8)
    n = len(X); kp = kept(X, Y, 5)
    NUM['steps'] = dict(n=n, d=5, perp=8, kl0=hist[0], kl1=hist[-1], kept=kp)
    pw, gap, y0 = 142, 24, 46
    xs = [6 + i * (pw + gap) for i in range(4)]
    titles = [('1 · Calculate pairwise', 'similarities (in 5-D)'), ('2 · Map to 2-D:', 'a random start'), ('3 · Optimize the', 'low-D map'), ('4 · Visualize', 'the results')]
    subs = ['p<tspan dy="3" style="font-size:.75em">ij</tspan><tspan dy="-3">: darker = likelier neighbors</tspan>', 'every point near the middle', f'mismatch {hist[0]:.2f} → {hist[-1]:.2f}', 'three groups, apart']
    cols = ['p-blue', 'p-slate', 'p-gold', 'p-teal']
    for i, x in enumerate(xs):
        g += pill(x, 4, pw, cols[i], *titles[i])
        g += frame(x, y0, pw, pw) + text(x + pw / 2, y0 + pw + 18, subs[i], 'sm', 'middle')
        if i < 3: g += '<g class="p-slate">' + arrow(x + pw + 3, y0 + pw / 2, x + pw + gap - 3, y0 + pw / 2, 'ps', 2, 7) + '</g>'
    # 1: heat map of P, rows and columns ordered by group
    cs = (pw - 12) / n; mx = P.max(); o = '<g class="p-blue">'
    for i in range(n):
        for j in range(n):
            v = (P[i, j] / mx) ** 0.5
            if i != j and v > 0.08: o += f'<rect class="pd" x="{f(xs[0] + 6 + j * cs)}" y="{f(y0 + 6 + i * cs)}" width="{f(cs + .2)}" height="{f(cs + .2)}" style="opacity:{v:.2f}"/>'
    g += o + '</g>'
    NUM['steps']['within'] = float(sum(P[i, j] for i in range(n) for j in range(n) if lab[i] == lab[j]) / P.sum())
    # 2 and 4: scatter
    for x, Z, sc in ((xs[1], Y0, None), (xs[3], Y, None)):
        M = fitbox(Z, x + 4, y0 + 4, pw - 8, pw - 8, pad=10)
        g += dots(M, Z, lab, ['p-blue', 'p-orange', 'p-green'], 3.2)
    # 3: KL curve
    x = xs[2]; hmax = max(hist); L = len(hist)
    X_ = lambda k: x + 14 + k / (L - 1) * (pw - 24); Y_ = lambda v: y0 + 12 + (1 - v / hmax) * (pw - 30)
    g += f'<line x1="{f(x + 14)}" y1="{f(y0 + pw - 18)}" x2="{f(x + pw - 10)}" y2="{f(y0 + pw - 18)}" style="stroke:var(--line);stroke-width:1"/>'
    g += '<g class="p-gold"><path class="ps" d="M' + ' L'.join(f'{f(X_(k))},{f(Y_(v))}' for k, v in enumerate(hist)) + '" style="fill:none;stroke-width:2.2"/></g>'
    g += text(x + 14, y0 + pw - 6, '0', 'sm') + text(x + pw - 10, y0 + pw - 6, f'{L} steps', 'sm', 'end')
    OUT['steps'] = svg((W, H), f'The four steps of t-SNE (calculate pairwise similarities, map to 2-D, optimize the map, visualize the results), computed on {n} points in three groups in 5 dimensions with perplexity 8. 1: a heat map of the neighbor probabilities p_ij, ordered by group; the dark blocks on the diagonal show that {100 * NUM["steps"]["within"]:.0f} percent of the probability stays inside the groups. 2: the random start, every point near the middle of the 2-D picture. 3: the mismatch (Kullback-Leibler divergence) falling from {hist[0]:.2f} to {hist[-1]:.2f} over {L} steps. 4: the final map, with the three groups apart.', g)

# ================================================================== 3. the heavy tail: Gaussian in high-D, Student-t in the map
def tail():
    W, H = 640, 204; g = ''
    M = Map([0, 5, 0, 1.05], 60, 8, 560, 166, iso=False, pad=4)
    for v in (0, .5, 1): g += f'<line x1="{f(M.X(0))}" y1="{f(M.Y(v))}" x2="{f(M.X(5))}" y2="{f(M.Y(v))}" style="stroke:var(--line);stroke-width:.8"/>' + text(M.X(0) - 6, M.Y(v) + 4, f'{v:g}', 'sm', 'end')
    for d in range(6): g += text(M.X(d), M.Y(0) + 16, str(d), 'sm', 'middle')
    g += text(M.X(5), M.Y(0) + 32, 'distance between two points', 'sm', 'end')
    d = np.linspace(0, 5, 200)
    gau, stu = np.exp(-d ** 2 / 2), 1 / (1 + d ** 2)
    g += '<g class="p-blue"><path class="ps" d="M' + ' L'.join(f'{f(M.X(a))},{f(M.Y(b))}' for a, b in zip(d, gau)) + '" style="fill:none;stroke-width:2.6"/></g>'
    g += '<g class="p-rose"><path class="ps" d="M' + ' L'.join(f'{f(M.X(a))},{f(M.Y(b))}' for a, b in zip(d, stu)) + '" style="fill:none;stroke-width:2.6"/></g>'
    g3, s3 = math.exp(-4.5), 1 / 10
    NUM['tail'] = dict(g3=g3, s3=s3, ratio=s3 / g3)
    for v, cls in ((g3, 'p-blue'), (s3, 'p-rose')): g += f'<g class="{cls}"><circle class="pd" cx="{f(M.X(3))}" cy="{f(M.Y(v))}" r="4.5"/></g>'
    g += '<g class="p-blue">' + halo(M.X(1.5), M.Y(.66), 'Gaussian bell: similarity in the data (p)', 'sm pt', None, True) + halo(M.X(3) + 8, M.Y(g3) + 14, f'{g3:.3f}', 'sm pt', None, True) + '</g>'
    g += '<g class="p-rose">' + halo(M.X(2.6), M.Y(.36), 'Student-t: similarity in the map (q), heavy tail', 'sm pt', None, True) + halo(M.X(3) + 8, M.Y(s3) - 6, f'{s3:.3f}', 'sm pt', None, True) + '</g>'
    OUT['tail'] = svg((W, H), f'Two curves of similarity against distance, both 1 at distance 0. The Gaussian bell used in the data falls to {g3:.3f} at distance 3; the Student-t curve used in the map is still {s3:.3f} there, about {s3 / g3:.0f} times higher.', g)

# ================================================================== 4. perplexity on digit images
def perp():
    W, H = 640, 214; g = ''
    ps = [2, 5, 30, 100]; NUM['perp'] = dict(n=len(SX), ps=ps, kept=[])
    pw = 152
    for i, p in enumerate(ps):
        Z = tsne(SX, p, 'digits600'); kk = kept(SX, Z); NUM['perp']['kept'].append(kk)
        x = 4 + i * (pw + 8)
        g += bold(x + pw / 2, 16, f'perplexity {p}', 'sm', 'middle') + frame(x, 24, pw, pw)
        g += dots(fitbox(Z, x + 2, 26, pw - 4, pw - 4), Z, SY, PAL8, 1.8)
        g += text(x + pw / 2, 192, f'neighbors kept {100 * kk:.0f}%', 'sm', 'middle')
    g += text(150, 210, 'digit:', 'sm', 'end') + legend8(166, 210)
    OUT['perp'] = svg((W, H), f't-SNE of the same {len(SX)} handwritten digit images (digits 0 to 7, colored by the true digit, which t-SNE does not see) at perplexity ' + ', '.join(map(str, ps)) + '. At perplexity 2 each digit breaks into many small clumps; at 5 and 30 the digits form clear groups; at 100 the groups are rounder and closer. Share of each image\'s 10 nearest neighbors kept: ' + ', '.join(f'{100 * k:.0f}' for k in NUM['perp']['kept']) + ' percent.', g)

# ================================================================== 5. UMAP in four steps (deck slide 118) on a small roll
def umap_steps():
    W, H = 640, 228; g = ''
    X, t, b6 = roll(260, 7, 14.0, 0.6)
    NN, MID = 8, 20                                    # n_neighbors (counts the point itself); the round shown in panel 3
    def go():
        import umap
        from umap.umap_ import nearest_neighbors
        r = umap.UMAP(n_neighbors=NN, min_dist=0.1, random_state=0, compatibility_layout=True, n_epochs=[MID, 500]).fit(X)
        ki = nearest_neighbors(X, NN, 'euclidean', {}, False, np.random.RandomState(0))[0]
        return [np.array(e) for e in r.embedding_list_], r.embedding_, r.graph_.tocoo(), ki
    Ls, Z, G, KI = cached(('umap_steps', 'roll260h14s06', NN, MID), go)
    assert np.allclose(Z, umap_fit(X, NN, 0.1, 'roll260h14s06', keep=True)[0])     # same final picture as a plain fit
    assert (KI[:, 0] == np.arange(len(X))).all()                                   # each list starts with the point itself
    Zmid = Ls[0]
    E = [(i, j, w) for i, j, w in zip(G.row, G.col, G.data) if i < j]
    cross = sum(1 for i, j, w in E if abs(t[i] - t[j]) > np.pi)
    NUM['umap_steps'] = dict(n=len(X), nn=NN, k=NN - 1, edges=len(E), cross=cross, kept=kept(X, Z), mid=MID, epochs=500)
    sh = lambda p: (p[0] + 0.3 * p[1], p[2] + 0.2 * p[1])                       # oblique view of the 3-D roll
    S = np.array([sh(p) for p in X])
    pw, gap = 146, 18; xs = [2 + i * (pw + gap) for i in range(4)]; y0 = 46
    titles = [('1 · Compute the', 'k nearest neighbors'), ('2 · Build the fuzzy', 'neighbor graph'), ('3 · Optimize the', '2-D layout'), ('4 · Visualize', 'the result')]
    cols = ['p-blue', 'p-purple', 'p-gold', 'p-teal']
    subs = [(f'{NN - 1} nearest neighbors each', f'(n_neighbors {NN} counts itself)'), (f'{len(E):,} weighted links', f'{cross} cross between layers'),
            (f'after {MID} of 500 rounds:', 'links pull, the rest push'), ('colors follow the sheet,', 'torn in a few places')]
    wmax = max(w for *_, w in E)
    def links(M, P2, op):
        o = ''
        for lo, hi, sw in ((0, 1 / 3, .45), (1 / 3, 2 / 3, .9), (2 / 3, 1.01, 1.5)):   # three link strengths, one path each
            d = ''.join(f'M{f(M.X(P2[i, 0]))} {f(M.Y(P2[i, 1]))}L{f(M.X(P2[j, 0]))} {f(M.Y(P2[j, 1]))}' for i, j, w in E if lo <= w / wmax < hi)
            o += f'<path d="{d}" style="fill:none;stroke:var(--ink-2);stroke-width:{sw};opacity:{op}"/>'
        return o
    for i, x in enumerate(xs):
        g += pill(x, 4, pw, cols[i], *titles[i]) + frame(x, y0, pw, pw)
        g += text(x + pw / 2, y0 + pw + 16, subs[i][0], 'sm', 'middle') + text(x + pw / 2, y0 + pw + 30, subs[i][1], 'sm', 'middle')
        if i < 3: g += '<g class="p-slate">' + arrow(x + pw + 2, y0 + pw / 2, x + pw + gap - 2, y0 + pw / 2, 'ps', 2, 6) + '</g>'
    box = lambda x, P2: fitbox(P2, x + 3, y0 + 3, pw - 6, pw - 6, pad=6)
    # 1: three points on different layers, each with its nearest neighbors; everything else faint
    M = box(xs[0], S); g += '<g style="opacity:.3">' + dots(M, S, b6, SEQ6, 1.7) + '</g>'
    picks = [int(np.argmin(abs(t - tt) + abs(X[:, 1] - 7) / 7)) for tt in (2.2 * np.pi, 3.0 * np.pi, 3.9 * np.pi)]
    for p in picks:
        cls = SEQ6[b6[p]]
        g += f'<g class="{cls}"><path class="ps" d="' + ''.join(f'M{f(M.X(S[p, 0]))} {f(M.Y(S[p, 1]))}L{f(M.X(S[q, 0]))} {f(M.Y(S[q, 1]))}' for q in KI[p, 1:]) + '" style="fill:none;stroke-width:1.4"/>'
        g += ''.join(f'<circle class="pd" cx="{f(M.X(S[q, 0]))}" cy="{f(M.Y(S[q, 1]))}" r="2.4"/>' for q in KI[p, 1:])
        g += f'<circle class="ps" cx="{f(M.X(S[p, 0]))}" cy="{f(M.Y(S[p, 1]))}" r="4.2" style="fill:var(--surface);stroke-width:2"/></g>'
    NUM['umap_steps']['picks_same_layer'] = bool(all(abs(t[q] - t[p]) < np.pi for p in picks for q in KI[p, 1:]))
    # 2: the whole weighted graph in 3-D;  3: partway through the layout;  4: the final picture
    M = box(xs[1], S); g += links(M, S, .55) + dots(M, S, b6, SEQ6, 1.9)
    M = box(xs[2], Zmid); g += links(M, Zmid, .3) + dots(M, Zmid, b6, SEQ6, 1.9)
    M = box(xs[3], Z); g += dots(M, Z, b6, SEQ6, 2.3)
    OUT['umap_steps'] = svg((W, H), f'The four steps of UMAP on {len(X)} points of a rolled sheet in 3-D, colored by position along the sheet. 1: compute the nearest neighbors; three points are highlighted, each linked to its {NN - 1} nearest neighbors, all on its own layer of the roll. 2: build the fuzzy neighbor graph, {len(E):,} weighted links, thicker for stronger; {cross} of them cross between layers. 3: optimize the 2-D layout; after {MID} of 500 rounds the linked points are being pulled together. 4: the result, where the colors follow the sheet in order, the strip torn in a few places.', g)

# ================================================================== 6. UMAP settings on digit images
def umap_params():
    W, H = 640, 214; g = ''
    sets = [(5, .1), (15, .1), (50, .1), (15, .8)]; NUM['umap_params'] = dict(sets=sets, kept=[])
    pw = 152
    for i, (nn, md) in enumerate(sets):
        Z = umap_fit(SX, nn, md, 'digits600'); kk = kept(SX, Z); NUM['umap_params']['kept'].append(kk)
        x = 4 + i * (pw + 8)
        g += bold(x + pw / 2, 16, f'n_neighbors {nn}, min_dist {md:g}', 'sm', 'middle') + frame(x, 24, pw, pw)
        g += dots(fitbox(Z, x + 2, 26, pw - 4, pw - 4), Z, SY, PAL8, 1.8)
        g += text(x + pw / 2, 192, f'neighbors kept {100 * kk:.0f}%', 'sm', 'middle')
    g += text(150, 210, 'digit:', 'sm', 'end') + legend8(166, 210)
    OUT['umap_params'] = svg((W, H), 'UMAP of the same 600 digit images with four settings: n_neighbors 5, 15 and 50 with min_dist 0.1, and n_neighbors 15 with min_dist 0.8. With min_dist 0.1 the three neighbor settings give similar pictures of tight groups, placed differently; a large min_dist spreads each group out. Share of neighbors kept: ' + ', '.join(f'{100 * k:.0f}' for k in NUM['umap_params']['kept']) + ' percent.', g)

# ================================================================== 7. t-SNE vs UMAP, and UMAP placing new points
def vs():
    W, H = 640, 250; g = ''
    r = np.random.default_rng(1); idx = r.permutation(len(DX)); tr, te = np.sort(idx[:1100]), np.sort(idx[1100:])
    Zt = tsne(DX, 30, 'digits_all')
    Zu, red = umap_fit(DX[tr], 15, 0.1, 'digits_tr1100', keep=True)
    Zn = cached(('umap_transform', 'digits_tr1100_te'), lambda: red.transform(DX[te]))
    kt, ku = kept(DX, Zt), kept(DX[tr], Zu)
    # where do the new points land? label of the nearest training point in the UMAP picture
    D = ((Zn[:, None] - Zu[None]) ** 2).sum(-1); acc = float(np.mean(DY[tr][D.argmin(1)] == DY[te]))
    NUM['vs'] = dict(n=len(DX), ntr=len(tr), nte=len(te), kept_tsne=kt, kept_umap=ku, acc_new=acc)
    for x0, title in ((6, f't-SNE, perplexity 30: all {len(DX):,} images'), (330, f'UMAP: fitted on {len(tr):,}, then {len(te)} new ones placed')):
        g += bold(x0 + 152, 16, title, 'sm', 'middle') + frame(x0, 24, 304, 196)
    g += dots(fitbox(Zt, 8, 26, 300, 192), Zt, DY, PAL8, 1.5)
    Mu = fitbox(np.vstack([Zu, Zn]), 332, 26, 300, 192)
    g += dots(Mu, Zu, DY[tr], PAL8, 1.5) + dots(Mu, Zn, DY[te], PAL8, 2.6, ring=True)
    g += text(158, 236, 'no way to add a new image later', 'sm', 'middle')
    g += text(482, 236, f'rings = new images; {100 * acc:.0f}% land among their own digit', 'sm', 'middle')
    g += text(150, 250, 'digit:', 'sm', 'end') + legend8(166, 250)
    OUT['vs'] = svg((W, 256), f'Two pictures of the handwritten digits 0 to 7. Left: t-SNE of all {len(DX):,} images at perplexity 30. Right: UMAP fitted on {len(tr):,} of them; the other {len(te)} images are then placed into the fitted picture with transform, drawn as rings, and {100 * acc:.0f} percent land next to an image of the same digit. Neighbors kept: t-SNE {100 * kt:.0f} percent, UMAP {100 * ku:.0f} percent.', g)

# ================================================================== 8. autoencoder: encoder, code, decoder
def ae():
    W, H = 640, 200; g = ''
    def col(x, n, cls, lab, top=24, h=150):
        o = f'<g class="{cls}">'; s = h / n
        for i in range(n): o += f'<rect class="pf" x="{x}" y="{f(top + i * s + 2)}" width="26" height="{f(s - 4)}" rx="3" style="stroke-width:1.2"/>'
        return o + '</g>' + text(x + 13, top + h + 18, lab, 'sm', 'middle', ' style="font-weight:700"')
    g += col(30, 8, 'p-blue', 'input x')
    g += '<g class="p-teal"><path class="pf" d="M72,28 L232,78 L232,122 L72,170 z" style="stroke-width:1.6"/>' + text(152, 104, 'encoder', 'pt h', 'middle') + '</g>'
    g += col(250, 2, 'p-gold', 'code z', 70, 60)
    g += '<g class="p-purple"><path class="pf" d="M294,78 L454,28 L454,170 L294,122 z" style="stroke-width:1.6"/>' + text(374, 104, 'decoder', 'pt h', 'middle') + '</g>'
    g += col(472, 8, 'p-blue', 'rebuilt x̂')
    g += '<g class="p-rose"><path class="ps" d="M512,99 L600,99" style="stroke-width:1.6;stroke-dasharray:4 3"/>' + text(600, 92, 'error', 'sm pt', 'end', ' style="font-weight:700"') + text(600, 116, '‖x − x̂‖²', 'sm pt', 'end') + '</g>'
    g += text(263, 192, 'a short code forces the network to keep what matters', 'sm', 'middle')
    OUT['ae'] = svg((W, H), 'An autoencoder: an input of eight numbers goes through an encoder that narrows to a code of two numbers, then through a decoder that widens back to eight numbers. Training lowers the error between the input and the rebuilt output.', g)

# ================================================================== 9. run to run: does a different seed change the picture?
def stab():
    from sklearn.manifold import TSNE
    import umap
    def agree(Es):                            # mean share of 10 nearest neighbors two runs have in common, over the pairs
        return float(np.mean([kept(A, B) for a, A in enumerate(Es) for B in Es[a + 1:]]))
    seeds = (0, 1, 2)
    E = {
        'tsne': [cached(('stab', 'tsne_pca', s), lambda: TSNE(2, perplexity=30, init='pca', learning_rate='auto', random_state=s).fit_transform(SX)) for s in seeds],
        'tsne_rand': [cached(('stab', 'tsne_rand', s), lambda: TSNE(2, perplexity=30, init='random', learning_rate='auto', random_state=s).fit_transform(SX)) for s in seeds],
        'umap': [cached(('stab', 'umap', s), lambda: umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=s, compatibility_layout=True).fit_transform(SX)) for s in seeds],
    }
    NUM['stab'] = dict(n=len(SX), runs=len(seeds), **{k: agree(v) for k, v in E.items()})

for fn in (curved, steps, tail, perp, umap_steps, umap_params, vs, ae, stab): fn()

# ------------------------------------------------------------------ checks on what the prose says
c = NUM['curved']; assert c['order'] > .9 and 59 < c['arc'] < 60 and abs(c['straight'] - 2 * math.pi) < 1e-12 and c['kept_umap'] > c['kept_pca'] + .2
s = NUM['steps']; assert s['kl1'] < s['kl0'] / 2 and s['within'] > .9 and s['kept'] > .5
assert NUM['tail']['ratio'] > 9
k = NUM['perp']['kept']; assert k[0] < max(k[1:])
u = NUM['umap_steps']; print('cross', u['cross'], u['edges']); assert u['cross'] <= .03 * u['edges'] and u['picks_same_layer']
st = NUM['stab']; assert st['umap'] < st['tsne_rand'] < st['tsne']          # "not more stable than t-SNE here"
v = NUM['vs']; assert v['acc_new'] > .9
json.dump({**OUT, '_num': NUM}, open(os.path.join(HERE, 'fig57.json'), 'w'), indent=0, default=float)
print(json.dumps(NUM, indent=1, default=float))
for kk, vv in OUT.items(): print(f'{kk:12s} {len(vv):7d} chars')
