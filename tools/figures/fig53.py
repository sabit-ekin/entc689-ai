"""Section 5.3 (DBSCAN): computed figures.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn python fig53.py
Writes fig53.json (one SVG string per figure, plus _num with every number the section quotes).
Conventions, as in scikit-learn: a point's eps-neighborhood holds every point at distance <= eps, the point itself
included, and a point is a core point when that count is at least MinPts (min_samples)."""
import json, os
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn import cluster, datasets
from sklearn.neighbors import NearestNeighbors
from svgkit import f, arrow, text
from fig51 import Map, box_of, pts, dots, cross, frame, svg, licon, PAL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}

# ------------------------------------------------------------------ DBSCAN written out, checked against scikit-learn
def dbscan(X, eps, m):
    """labels (-1 = noise) and core mask; clusters grow from core points in index order"""
    X = np.asarray(X, float).reshape(len(X), -1)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    N = [np.flatnonzero(D[i] <= eps) for i in range(len(X))]
    core = np.array([len(nb) >= m for nb in N])
    lab = np.full(len(X), -1); c = 0
    for i in range(len(X)):
        if lab[i] != -1 or not core[i]: continue
        lab[i] = c; queue = [i]
        while queue:
            p = queue.pop()
            for q in N[p]:
                if lab[q] == -1:
                    lab[q] = c
                    if core[q]: queue.append(q)
        c += 1
    return lab, core
def check(X, eps, m):
    """same core points as scikit-learn, and the same partition of the core points (borders can differ only by ties)"""
    lab, core = dbscan(X, eps, m)
    sk = cluster.DBSCAN(eps=eps, min_samples=m).fit(np.asarray(X, float).reshape(len(X), -1))
    skc = np.zeros(len(lab), bool); skc[sk.core_sample_indices_] = True
    assert (skc == core).all()
    a, b = lab[core], sk.labels_[core]
    assert len(set(zip(a, b))) == len(set(a)) == len(set(b))
    assert ((lab == -1) == (sk.labels_ == -1)).all()
    return lab, core
def by_size(lab):
    """renumber clusters by size, largest first, so colors are stable; noise stays -1"""
    ids = sorted(set(lab[lab >= 0].tolist()), key=lambda j: -(lab == j).sum())
    out = np.full(len(lab), -1)
    for t, j in enumerate(ids): out[lab == j] = t
    return out
def kinds(lab, core):
    return np.where(core, 2, np.where(lab >= 0, 1, 0))   # 2 core, 1 border, 0 noise
def typed(M, X, lab, core, r=3.4):
    """core: filled in its cluster color; border: ring in its cluster color; noise: small dark dot"""
    out = ''
    for j in sorted(set(lab[lab >= 0].tolist())):
        cl = PAL[j % len(PAL)]
        c = ''.join(f'<circle class="pd" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r}"/>' for p in X[(lab == j) & core])
        b = ''.join(f'<circle class="ps" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r * .85}" style="fill:var(--surface);stroke-width:1.6"/>' for p in X[(lab == j) & ~core])
        out += f'<g class="{cl}">{c}{b}</g>'
    out += '<g style="fill:var(--ink)">' + ''.join(f'<circle cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r * .7}"/>' for p in X[lab < 0]) + '</g>'
    return out
def ring(M, p, eps, cls, w=1.6, dash='5 4', op=1):
    return f'<g class="{cls}"><circle class="ps" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{f(eps * M.sx)}" style="stroke-width:{w};stroke-dasharray:{dash};opacity:{op};fill:var(--ps);fill-opacity:.35"/></g>'
def bold(x, y, s, cls='sm pt', anchor=None): return text(x, y, s, cls, anchor, ' style="font-weight:700"')
def knee(d):
    """the knee of an increasing curve: the point farthest below the chord from its first to its last value"""
    xs = np.linspace(0, 1, len(d)); ys = (d - d[0]) / (d[-1] - d[0])
    return int(np.argmax(xs - ys))

# the main data set: two moons and 30 scattered points (used by several figures, so the numbers agree)
MX, _ = datasets.make_moons(n_samples=300, noise=.06, random_state=1)
MX = np.vstack([MX, np.random.default_rng(1).uniform([-1.3, -.8], [2.3, 1.3], (30, 2))])
M_PTS = 4                                   # MinPts = 2 x dimension
KD = np.sort(NearestNeighbors(n_neighbors=M_PTS).fit(MX).kneighbors(MX)[0][:, M_PTS - 1])   # column 0 is the point itself
KI = knee(KD); M_EPS = float(KD[KI])

# ================================================================== 1. the idea: dense regions and noise
def idea():
    lab, core = check(MX, M_EPS, M_PTS); lab = by_size(lab)
    W, H = 640, 250
    box = box_of(MX, .04)
    g = ''
    for c, (title) in enumerate(('The data', 'DBSCAN: dense regions and noise')):
        x0 = 4 + c * 320
        M = Map(box, x0, 26, 312, 196, pad=8)
        gg = frame(x0, 4, 312, 242) + text(x0 + 156, 21, title, 'h', 'middle')
        if c == 0: gg += pts(M, MX, None, 2.6)
        else:
            gg += typed(M, MX, lab, core, 2.8)
            ky = 236
            gg += f'<g class="p-blue"><circle class="pd" cx="{x0 + 40}" cy="{ky - 4}" r="4"/></g>' + text(x0 + 48, ky, 'cluster 1', 'sm')
            gg += f'<g class="p-orange"><circle class="pd" cx="{x0 + 128}" cy="{ky - 4}" r="4"/></g>' + text(x0 + 136, ky, 'cluster 2', 'sm')
            gg += f'<circle cx="{x0 + 216}" cy="{ky - 4}" r="3" style="fill:var(--ink)"/>' + text(x0 + 224, ky, f'noise ({(lab < 0).sum()})', 'sm')
        g += gg if c == 0 else f'<g class="f">{gg}</g>'
    OUT['idea'] = svg((W, H), f'Left: {len(MX)} points: two interlocking crescents and some scattered points. Right: DBSCAN colors the two crescents as two clusters and marks {(lab < 0).sum()} isolated points as noise, drawn as small dark dots.', g)
    NUM['idea'] = {'n': len(MX), 'noise': int((lab < 0).sum()), 'sizes': np.bincount(lab[lab >= 0]).tolist()}

# ================================================================== 2. the two parameters: eps and MinPts
def params():
    r = np.random.default_rng(53)
    X = np.vstack([r.normal([0, 0], .32, (28, 2)), r.uniform([1.4, -1.1], [4.4, 1.1], (9, 2))])
    eps, m = .5, 4
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); cnt = (D <= eps).sum(1)
    p = int(np.argmin((X ** 2).sum(1)))                       # the most central point of the dense group
    sparse = [i for i in range(28, len(X)) if cnt[i] == 2]
    q = sparse[0]
    W, H = 640, 230
    M = Map([-1.2, 4.7, -1.35, 1.35], 4, 4, 400, 222, pad=6)
    g = frame(4, 4, 400, 222)
    g += ring(M, X[p], eps, 'p-teal') + ring(M, X[q], eps, 'p-rose')
    g += pts(M, X, None, 3.2)
    inn = lambda i, cls: f'<g class="{cls}">' + ''.join(f'<circle class="pd" cx="{f(M.X(X[j][0]))}" cy="{f(M.Y(X[j][1]))}" r="3.6"/>' for j in np.flatnonzero(D[i] <= eps)) + '</g>'
    g += inn(p, 'p-teal') + inn(q, 'p-rose')
    # radius line for eps
    a = X[p]; b = a + np.array([0, eps])
    g += f'<line x1="{f(M.X(a[0]))}" y1="{f(M.Y(a[1]))}" x2="{f(M.X(b[0]))}" y2="{f(M.Y(b[1]))}" style="stroke:var(--ink);stroke-width:1.4"/>'
    g += bold(M.X(a[0]) + 5, M.Y(a[1] + eps / 2) + 4, 'ε', 'h')
    g += bold(M.X(X[p][0]) + 8, M.Y(X[p][1]) + 14, 'p', 'h') + bold(M.X(X[q][0]) + 8, M.Y(X[q][1]) + 14, 'q', 'h')
    t = f'<g class="p-teal">' + bold(420, 40, f'p: {cnt[p]} points within ε', 'pt h') + text(420, 60, f'{cnt[p]} ≥ MinPts = {m}: dense', 'sm') + '</g>'
    t += f'<g class="f p-rose">' + bold(420, 108, f'q: {cnt[q]} points within ε', 'pt h') + text(420, 128, f'{cnt[q]} < MinPts = {m}: not dense', 'sm') + '</g>'
    t += '<g class="f">' + text(420, 182, 'The count includes the', 'sm') + text(420, 199, 'point itself.', 'sm') + '</g>'
    OUT['params'] = svg((W, H), f'A tight group of points and a few scattered ones. A dashed circle of radius epsilon around the point p in the tight group holds {cnt[p]} points, at least MinPts = {m}, so p sits in a dense region. The same circle around a scattered point q holds only {cnt[q]} points, fewer than {m}.', g + t)
    NUM['params'] = {'eps': eps, 'm': m, 'p': int(cnt[p]), 'q': int(cnt[q])}

# ================================================================== 3. core, border and noise points
def kindsfig():
    r = np.random.default_rng(49)
    X = np.vstack([r.normal([0, 0], .42, (22, 2)), r.uniform([-2.2, -1.6], [2.6, 1.6], (12, 2))])
    eps, m = .5, 5
    lab, core = check(X, eps, m); lab = by_size(lab); k = kinds(lab, core)
    c0 = np.flatnonzero(k == 2)[np.argmin((X[k == 2] ** 2).sum(1))]
    bs = np.flatnonzero(k == 1); b0 = bs[np.argmax((X[bs] ** 2).sum(1))]
    ns = np.flatnonzero(k == 0); n0 = ns[np.argmin(((X[ns] - X[b0]) ** 2).sum(1))]
    W, H = 640, 250
    M = Map([-2.4, 2.8, -1.8, 1.8], 4, 4, 388, 242, pad=6)
    g = frame(4, 4, 388, 242)
    g += ring(M, X[c0], eps, 'p-blue') + ring(M, X[b0], eps, 'p-gold') + ring(M, X[n0], eps, 'p-slate')
    g += typed(M, X, lab, core, 3.8)
    g += bold(M.X(X[c0][0]) - 10, M.Y(X[c0][1]) - 8, 'core', 'sm', 'end')
    g += bold(M.X(X[b0][0]) + 10, M.Y(X[b0][1]) - 8, 'border', 'sm')
    g += bold(M.X(X[n0][0]) + 10, M.Y(X[n0][1]) - 8, 'noise', 'sm')
    cards = [('p-blue', 'Core point', f'at least MinPts = {m}', 'points within ε', 'core'),
             ('p-gold', 'Border point', 'fewer than MinPts, but', 'within ε of a core point', 'border'),
             ('p-slate', 'Noise point', 'neither: not dense and', 'not near a dense point', 'noise')]
    for i, (cls, t, a, b, kind) in enumerate(cards):
        y = 6 + i * 82
        gg = f'<g class="{cls}"><rect class="pf" x="404" y="{y}" width="232" height="74" rx="10" style="stroke-width:1.4"/>' + bold(436, y + 24, t, 'pt h') + '</g>'
        if kind == 'core': gg += f'<g class="p-blue"><circle class="pd" cx="420" cy="{y + 19}" r="5"/></g>'
        if kind == 'border': gg += f'<g class="p-blue"><circle class="ps" cx="420" cy="{y + 19}" r="4.4" style="fill:var(--surface);stroke-width:1.8"/></g>'
        if kind == 'noise': gg += f'<circle cx="420" cy="{y + 19}" r="3.6" style="fill:var(--ink)"/>'
        gg += text(416, y + 46, a, 'sm') + text(416, y + 63, b, 'sm')
        g += gg if i == 0 else f'<g class="f">{gg}</g>'
    OUT['kinds'] = svg((W, H), f'A cluster of points with some scattered points around it, epsilon {eps}, MinPts {m}. Three dashed circles of radius epsilon: around a core point in the middle, which holds at least {m} points; around a border point at the edge, which holds fewer but includes a core point; and around a noise point, which holds neither. Cards on the right define the three kinds. Core points are filled, border points are rings, noise points are small dark dots.', g)
    NUM['kinds'] = {'eps': eps, 'm': m, 'core': int((k == 2).sum()), 'border': int((k == 1).sum()), 'noise': int((k == 0).sum())}

# ================================================================== 4. density-reachable and density-connected
def reach():
    P = {'p': (0, 0), 'p₁': (.9, .3), 'p₂': (1.8, .1), 'q': (2.7, .4), 'h': (-.5, -.6), 'o': (5.6, .1), 'a': (4.75, .4), 'b': (6.45, .4)}
    names = list(P); X = np.array([P[k] for k in names], float)
    eps, m = 1.0, 3
    lab, core = check(X, eps, m); k = dict(zip(names, kinds(lab, core)))
    assert [k[n] for n in ('p', 'p₁', 'p₂', 'o')] == [2] * 4 and [k[n] for n in ('q', 'h', 'a', 'b')] == [1] * 4
    assert lab[names.index('q')] == lab[names.index('p')] and lab[names.index('a')] == lab[names.index('b')] != lab[names.index('p')]
    W, H = 640, 210
    M = Map([-1.2, 7.6, -1.25, 1.75], 4, 4, 632, 202, pad=4)
    g = frame(4, 4, 632, 202)
    for n in ('p', 'p₁', 'p₂'): g += ring(M, P[n], eps, 'p-blue', 1.2, '4 4', .9)
    g += ring(M, P['o'], eps, 'p-orange', 1.2, '4 4', .9)
    sh = lambda a, b, s=7: (np.array(a) + (np.array(b) - np.array(a)) * s / (np.hypot(*(np.subtract(b, a))) * M.sx))
    for a, b, cls in (('p', 'p₁', 'p-blue'), ('p₁', 'p₂', 'p-blue'), ('p₂', 'q', 'p-blue'), ('o', 'a', 'p-orange'), ('o', 'b', 'p-orange')):
        s, e = sh(P[a], P[b]), sh(P[b], P[a])
        g += f'<g class="{cls}">' + arrow(M.X(s[0]), M.Y(s[1]), M.X(e[0]), M.Y(e[1]), 'ps', 2, 8) + '</g>'
    lab2 = np.where(lab == lab[0], 0, 1)
    g += typed(M, X, lab2, core, 4.6)
    off = {'p': (-12, 4), 'p₁': (0, -10), 'p₂': (0, -10), 'q': (10, -6), 'h': (-12, 4), 'o': (0, -10), 'a': (-10, -8), 'b': (10, -8)}
    for n in names:
        dx, dy = off[n]
        g += bold(M.X(P[n][0]) + dx, M.Y(P[n][1]) + dy, n, 'h', 'end' if dx < 0 else ('middle' if dx == 0 else None))
    g += '<g class="p-blue">' + bold(M.X(1.3), 186, 'q is density-reachable from p:', 'sm pt', 'middle') + text(M.X(1.3), 201, 'a chain of core points leads to it', 'sm', 'middle') + '</g>'
    g += '<g class="p-orange">' + bold(M.X(5.6), 186, 'a and b are density-connected:', 'sm pt', 'middle') + text(M.X(5.6), 201, 'both are reachable from the core point o', 'sm', 'middle') + '</g>'
    OUT['reach'] = svg((W, H), 'Left: a chain of core points p, p1, p2, each with a dashed circle of radius epsilon, and arrows p to p1 to p2 to q; the border point q is density-reachable from p. Right: a core point o with two border points a and b on either side, arrows from o to each; a and b are too far apart to reach each other, but both are reachable from o, so they are density-connected and belong to the same cluster.', g)

# ================================================================== 5. the algorithm as a flowchart
def flow():
    W, H = 640, 246
    g = ''
    def box(x, y, w, h, cls, icn, t, lines):
        o = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="12" style="stroke-width:1.6"/>'
        o += (licon(icn, x + 10, y + 9, 20) if icn else '') + bold(x + (36 if icn else 12), y + 25, t, 'pt h')
        o += ''.join(text(x + 12, y + 47 + 17 * i, s, 'sm') for i, s in enumerate(lines)) + '</g>'
        return o
    g += box(6, 10, 136, 78, 'p-slate', 'data', 'Start', ['every point', 'is unvisited'])
    g += f'<g class="p-slate">{arrow(144, 49, 162, 49, "ps", 2)}</g>' + box(164, 10, 136, 78, 'p-blue', 'quest', '1. Pick', ['an unvisited', 'point p'])
    g += f'<g class="p-slate">{arrow(302, 49, 320, 49, "ps", 2)}</g>' + box(322, 10, 136, 78, 'p-teal', 'graph', '2. Count', ['points within', 'ε of p'])
    cx, cy, hw, hh = 552, 49, 80, 40
    dia = f'<g class="p-gold"><path class="pf" d="M{cx - hw},{cy} L{cx},{cy - hh} L{cx + hw},{cy} L{cx},{cy + hh} z" style="stroke-width:1.6"/>'
    dia += bold(cx, cy - 2, '3. Core point?', 'pt h', 'middle') + text(cx, cy + 16, 'count ≥ MinPts', 'sm', 'middle') + '</g>'
    g += f'<g class="p-slate">{arrow(460, 49, cx - hw - 2, 49, "ps", 2)}</g>' + dia
    yes = box(484, 124, 150, 78, 'p-green', 'kmeans', '4. Grow', ['a new cluster: add all', 'points reachable from p'])
    yes = f'<g class="p-green">{arrow(cx, cy + hh + 2, cx, 122, "ps", 2)}' + bold(cx + 8, 110, 'yes', 'sm pt') + '</g>' + yes
    no = box(322, 124, 140, 78, 'p-rose', 'anom', 'Noise, for now', ['it may still turn', 'out to be a border'])
    no = f'<g class="p-rose">{arrow(cx - 40, cy + 22, 420, 122, "ps", 2)}' + bold(470, 98, 'no', 'sm pt', 'end') + '</g>' + no
    g += f'<g class="f">{yes}{no}</g>'
    loop = '<g class="p-gold"><path class="ps" d="M559,204 V224 H232 V92" style="stroke-width:2;fill:none"/><path class="ps" d="M392,204 V224" style="stroke-width:2"/>'
    loop += '<path class="pd" d="M232,90 l-6,10 h12 z"/>' + bold(300, 240, 'repeat while unvisited points remain', 'sm pt', 'middle') + '</g>'
    stop = f'<g class="p-slate"><rect class="pf" x="6" y="124" width="196" height="40" rx="20" style="stroke-width:1.6"/>' + bold(104, 149, 'none left: stop', 'sm pt', 'middle') + '</g>'
    stop += f'<g class="p-slate">{arrow(190, 90, 150, 122, "ps", 1.8, 8)}</g>'
    g += f'<g class="f">{loop}{stop}</g>'
    OUT['flow'] = svg((W, H), 'Flowchart of DBSCAN. Start: every point is unvisited. Step 1: pick an unvisited point p. Step 2: count the points within epsilon of p. Step 3: is p a core point, with at least MinPts points? If yes, step 4: start a new cluster and add every point density-reachable from p. If no, mark p as noise for now; it may later turn out to be a border point of some cluster. Repeat while unvisited points remain; when none are left, stop.', g)

# ================================================================== 6. worked example: eight points on a line (the deck's toy data, corrected)
EX = [1, 2, 2.2, 2.5, 8, 8.3, 9, 15]
def example():
    X = np.array(EX, float)[:, None]
    eps, m = 1.0, 3
    lab, core = check(X, eps, m)
    D = np.abs(X - X.T); k = kinds(lab, core)
    rows = []
    for i, v in enumerate(EX):
        nb = [EX[j] for j in np.flatnonzero(D[i] <= eps + 1e-12)]
        rows.append({'x': v, 'nb': nb, 'n': len(nb), 'kind': ['noise', 'border', 'core'][k[i]]})
    clusters = [[EX[i] for i in np.flatnonzero(lab == c)] for c in range(lab.max() + 1)]
    NUM['example'] = {'eps': eps, 'm': m, 'rows': rows, 'clusters': clusters, 'noise': [EX[i] for i in np.flatnonzero(lab < 0)]}
    # the deck's version without 8.3: 8 and 9 have only two points each within eps
    X7 = np.array([1, 2, 2.2, 2.5, 8, 9, 15], float)[:, None]
    l7, c7 = check(X7, eps, m)
    NUM['example']['without83'] = {'clusters': int(l7.max() + 1), 'noise': X7[l7 < 0, 0].tolist()}
    # a smaller eps (the predict question): 0.6
    l6, c6 = check(X, .6, m)
    NUM['example']['eps06'] = {'clusters': [[EX[i] for i in np.flatnonzero(l6 == c)] for c in range(l6.max() + 1)], 'noise': [EX[i] for i in np.flatnonzero(l6 < 0)]}
    # the number line, with axis breaks: three segments at the same scale
    segs = [(0.6, 3.1), (7.6, 9.4), (14.6, 15.4)]; s = 104; x0 = 22; gap = 34
    pos = []; xa = x0
    for a, b in segs: pos.append((a, b, xa)); xa += (b - a) * s + gap
    def X_(v):
        for a, b, xs in pos:
            if a <= v <= b: return xs + (v - a) * s
    def axis(y):
        o = ''
        for i, (a, b, xs) in enumerate(pos):
            o += f'<line class="axis" x1="{f(xs)}" y1="{y}" x2="{f(xs + (b - a) * s)}" y2="{y}"/>'
            for t in np.arange(np.ceil(a), b + 1e-9, 1): o += f'<line class="axis" x1="{f(X_(t))}" y1="{y - 3}" x2="{f(X_(t))}" y2="{y + 3}"/>'
            if i: o += f'<path d="M{f(xs - gap / 2 - 5)},{y + 6} l6,-12 M{f(xs - gap / 2 + 1)},{y + 6} l6,-12" style="stroke:var(--ink-2);stroke-width:1.2"/>'
        return o
    W, H = 640, 104
    y = 62
    g = axis(y)
    nb2 = (X_(1), X_(3))
    g += f'<g class="p-teal"><rect class="pf" x="{f(nb2[0])}" y="{y - 30}" width="{f(nb2[1] - nb2[0])}" height="14" rx="7" style="stroke-width:1.2"/>' + bold((nb2[0] + nb2[1]) / 2, y - 37, 'ε-neighborhood of 2: from 1 to 3', 'sm pt', 'middle') + '</g>'
    g += ''.join(f'<circle cx="{f(X_(v))}" cy="{y}" r="5" style="fill:var(--ink)"/>' + text(X_(v), y + 24, f'{v:g}', 'sm', 'middle', ' style="font-weight:700"') for v in EX)
    OUT['exline'] = svg((W, H), 'A number line with the eight points 1, 2, 2.2, 2.5, 8, 8.3, 9 and 15, with breaks in the axis between the groups. A band marks the epsilon-neighborhood of the point 2, from 1 to 3.', g, 'fig')
    # the answer, colored by kind
    g = axis(y)
    for c, cl in ((0, 'p-blue'), (1, 'p-orange')):
        vs = [EX[i] for i in np.flatnonzero(lab == c)]
        g += f'<g class="{cl}"><rect class="pf" x="{f(X_(min(vs)) - 12)}" y="{y - 16}" width="{f(X_(max(vs)) - X_(min(vs)) + 24)}" height="32" rx="16" style="stroke-width:1.2;fill-opacity:.6"/>' + bold((X_(min(vs)) + X_(max(vs))) / 2, y - 24, f'cluster {c + 1}', 'sm pt', 'middle') + '</g>'
    g += bold(X_(15), y - 24, 'noise', 'sm', 'middle')
    for i, v in enumerate(EX):
        cl = PAL[lab[i]] if lab[i] >= 0 else None
        if k[i] == 2: g += f'<g class="{cl}"><circle class="pd" cx="{f(X_(v))}" cy="{y}" r="5.5"/></g>'
        elif k[i] == 1: g += f'<g class="{cl}"><circle class="ps" cx="{f(X_(v))}" cy="{y}" r="5" style="fill:var(--surface);stroke-width:2"/></g>'
        else: g += f'<circle cx="{f(X_(v))}" cy="{y}" r="4" style="fill:var(--ink)"/>'
        g += text(X_(v), y + 30, f'{v:g}', 'sm', 'middle', ' style="font-weight:700"')
    OUT['exsol'] = svg((W, H), 'The same number line colored by the result. Cluster 1 holds 1, 2, 2.2 and 2.5, where 1 is a border point drawn as a ring and the others are core points. Cluster 2 holds 8, 8.3 and 9, all core points. The point 15 is noise.', g, 'fig')

# ================================================================== 7. noisy shapes: k-means, single linkage, DBSCAN
def smiley():
    r = np.random.default_rng(7)
    t = r.uniform(0, 2 * np.pi, 170); face = np.c_[np.cos(t), np.sin(t)] + r.normal(0, .035, (170, 2))
    eyes = np.vstack([r.normal([-.38, .35], .06, (24, 2)), r.normal([.38, .35], .06, (24, 2))])
    a = r.uniform(np.radians(205), np.radians(335), 70); mouth = np.c_[.58 * np.cos(a), .58 * np.sin(a)] + r.normal(0, .035, (70, 2))
    return np.vstack([face, eyes, mouth, r.uniform(-1.35, 1.35, (22, 2))])
SMILEY = smiley()
def shapes():
    rows = [('Smiley', SMILEY, 4, .18, 5), ('Moons', MX, 2, M_EPS, M_PTS)]
    meth = ['k-means', 'Single linkage', 'DBSCAN']
    W = 640; left, top, cw, chh = 30, 24, 199, 150
    H = top + 2 * (chh + 6)
    body = ''.join(text(left + c * (cw + 4) + cw / 2, 16, nm, 'h', 'middle') for c, nm in enumerate(meth))
    num = {}
    for r_, (nm, X, k, eps, m) in enumerate(rows):
        y0 = top + r_ * (chh + 6)
        body += f'<text class="sm" transform="translate({left - 10},{y0 + chh / 2}) rotate(-90)" text-anchor="middle" style="font-weight:700">{nm}</text>'
        km = by_size(cluster.KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X))
        sl = by_size(cluster.AgglomerativeClustering(n_clusters=k, linkage='single').fit_predict(X))
        db, core = check(X, eps, m); db = by_size(db)
        num[nm] = {'k': k, 'eps': round(eps, 3), 'm': m, 'single': np.bincount(sl).tolist(), 'kmeans': np.bincount(km).tolist(),
                   'db_clusters': int(db.max() + 1), 'db_noise': int((db < 0).sum()), 'db_sizes': np.bincount(db[db >= 0]).tolist()}
        cap = [f'k = {k}', f'k = {k}: sizes {", ".join(map(str, num[nm]["single"]))}', f'{db.max() + 1} clusters, {(db < 0).sum()} noise']
        cells = ''
        for c, lab in enumerate((km, sl, db)):
            x = left + c * (cw + 4)
            M = Map(box_of(X, .04), x, y0, cw, chh - 16, pad=5)
            cell = frame(x, y0, cw, chh)
            if c < 2: cell += dots(M, X, lab, 1.9)
            else:
                cell += dots(M, X[db >= 0], db[db >= 0], 1.9)
                cell += '<g style="fill:var(--ink)">' + ''.join(f'<circle cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="1.9"/>' for p in X[db < 0]) + '</g>'
            cell += text(x + cw / 2, y0 + chh - 6, cap[c], 'sm', 'middle')
            cells += f'<g class="f">{cell}</g>' if c else cell
        body += cells
    OUT['shapes'] = svg((W, H), f'Two data sets with scattered noise, a smiley face (face outline, two eyes, a mouth) and two moons, clustered three ways. k-means cuts both into wedges. Single linkage puts almost everything into one cluster and gives the remaining clusters to a few noise points. DBSCAN finds the face, the mouth and both eyes, and both moons, and marks the scattered points as noise in black.', body, 'fig big xl')
    NUM['shapes'] = num
    # with MinPts = 2, DBSCAN is single linkage cut at height eps, with the singletons as noise
    for X, e in ((MX, .12), (SMILEY, .1)):
        lab, core = dbscan(X, e, 2)
        fc = fcluster(linkage(X, 'single'), e, 'distance')
        single = np.bincount(fc)[fc] == 1
        assert ((lab < 0) == single).all()
        a, b = lab[~single], fc[~single]
        assert len(set(zip(a, b))) == len(set(a)) == len(set(b))
    NUM['minpts2'] = True

# ================================================================== 8. choosing eps: the k-distance plot
def kdist():
    lab, core = check(MX, M_EPS, M_PTS); lab = by_size(lab)
    W, H = 640, 250
    n = len(KD); x0, y0, pw, ph = 52, 18, 300, 190
    ymax = float(np.ceil(KD.max() * 10) / 10)
    X_ = lambda i: x0 + i / (n - 1) * pw; Y_ = lambda v: y0 + ph - v / ymax * ph
    g = f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}"/>'
    for v in np.arange(0, ymax + 1e-9, .1):
        g += f'<line class="axis" x1="{x0 - 4}" y1="{f(Y_(v))}" x2="{x0}" y2="{f(Y_(v))}"/>' + text(x0 - 7, Y_(v) + 4, f'{v:.1f}', 'sm', 'end')
    g += text(x0 + pw / 2, y0 + ph + 30, f'points, sorted by that distance ({n})', 'sm', 'middle')
    g += f'<text class="sm" transform="translate({x0 - 38},{y0 + ph / 2}) rotate(-90)" text-anchor="middle">distance to {M_PTS - 1}rd nearest neighbor</text>'
    g += f'<g class="p-rose"><rect x="{f(X_(KI))}" y="{y0}" width="{f(x0 + pw - X_(KI))}" height="{ph}" style="fill:var(--ps)"/></g>'
    g += '<g class="p-blue"><path class="ps" d="M' + ' L'.join(f'{f(X_(i))},{f(Y_(v))}' for i, v in enumerate(KD)) + '" style="stroke-width:2.2;fill:none"/></g>'
    kg = f'<g class="p-gold"><line class="ps" x1="{x0}" x2="{f(X_(KI))}" y1="{f(Y_(M_EPS))}" y2="{f(Y_(M_EPS))}" style="stroke-width:1.8;stroke-dasharray:6 4"/>'
    kg += f'<circle class="pd" cx="{f(X_(KI))}" cy="{f(Y_(M_EPS))}" r="5"/>' + bold(X_(KI) - 10, Y_(M_EPS) - 12, f'knee: ε ≈ {M_EPS:.2f}', 'sm pt', 'end') + '</g>'
    kg += '<g class="p-rose">' + bold(X_(KI) + 6, y0 + 16, 'far from', 'sm pt') + bold(X_(KI) + 6, y0 + 31, 'neighbors', 'sm pt') + '</g>'
    g += f'<g class="f">{kg}</g>'
    M = Map(box_of(MX, .04), 370, 18, 266, 210, pad=6)
    res = frame(370, 4, 266, 242) + text(503, 20, f'DBSCAN, ε = {M_EPS:.2f}, MinPts = {M_PTS}', 'h', 'middle') + typed(M, MX, lab, core, 2.6)
    res += text(503, 240, f'{lab.max() + 1} clusters, {(lab < 0).sum()} noise points', 'sm', 'middle')
    g += f'<g class="f">{res}</g>'
    OUT['kdist'] = svg((W, H), f'Left: the k-distance plot of the two-moons data: for each of the {n} points, the distance to its {M_PTS - 1}rd nearest neighbor, sorted from small to large. The curve is flat and low for most points and shoots up for the last few. The knee, where it bends, is at about {M_EPS:.2f}; points to its right are far from their neighbors. Right: DBSCAN with epsilon {M_EPS:.2f} and MinPts {M_PTS} finds the two moons and {(lab < 0).sum()} noise points.', g)
    NUM['kdist'] = {'eps': M_EPS, 'm': M_PTS, 'k': M_PTS - 1, 'n': n, 'knee_i': KI, 'right': n - KI, 'clusters': int(lab.max() + 1), 'noise': int((lab < 0).sum())}

# ================================================================== 9. varying density: no single eps works; HDBSCAN
def density():
    r = np.random.default_rng(5)
    X = np.vstack([r.normal([0, 0], .25, (120, 2)), r.normal([1.2, 0], .25, (120, 2)), r.normal([4.2, .3], 1.0, (100, 2)), r.uniform([-1.5, -3.5], [8, 3.5], (30, 2))])
    W, H = 640, 236
    panels = []
    for eps in (.15, .5):
        lab, core = check(X, eps, 5); panels.append((f'DBSCAN, ε = {eps:g}', by_size(lab), core))
    h = cluster.HDBSCAN(min_cluster_size=20, copy=True).fit_predict(X)
    panels.append(('HDBSCAN', by_size(h), None))
    g = ''; num = {}
    box = box_of(X, .03)
    for c, (ttl, lab, core) in enumerate(panels):
        x0 = 4 + c * 212
        M = Map(box, x0, 26, 204, 180, pad=5)
        gg = frame(x0, 4, 204, 228) + text(x0 + 102, 20, ttl, 'h', 'middle')
        gg += dots(M, X[lab >= 0], lab[lab >= 0], 1.9) + '<g style="fill:var(--ink)">' + ''.join(f'<circle cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="1.7"/>' for p in X[lab < 0]) + '</g>'
        sizes = np.bincount(lab[lab >= 0]).tolist()
        gg += text(x0 + 102, 222, f'{len(sizes)} clusters, {(lab < 0).sum()} noise', 'sm', 'middle')
        num[ttl] = {'clusters': len(sizes), 'noise': int((lab < 0).sum()), 'sizes': sizes}
        g += gg if c == 0 else f'<g class="f">{gg}</g>'
    OUT['density'] = svg((W, H), 'Two tight groups side by side and one wide, sparse group, plus scattered points, clustered three times. DBSCAN with a small epsilon finds the two tight groups but calls the sparse group noise. DBSCAN with a large epsilon finds the sparse group but merges the two tight ones. HDBSCAN finds all three groups.', g, 'fig big')
    NUM['density'] = num

# ================================================================== 10. distances in many dimensions
def dims():
    r = np.random.default_rng(10)
    ds = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    con = []
    for d in ds:
        X = r.uniform(size=(500, d)); vals = []
        for q in r.uniform(size=(20, d)):
            dist = np.sqrt(((X - q) ** 2).sum(1)); vals.append((dist.max() - dist.min()) / dist.min())
        con.append(float(np.median(vals)))
    W, H = 760, 300
    x0, y0, pw, ph = 66, 34, 300, 196
    lx = lambda d: x0 + np.log10(d) / 3 * pw
    lmax = np.log10(max(con)); lmin = np.log10(min(con)) - .1
    ly = lambda v: y0 + ph - (np.log10(v) - lmin) / (lmax + .2 - lmin) * ph
    g = bold(x0 + pw / 2, 16, 'Far vs. near, as dimensions grow', 'h', 'middle')
    g += f'<line class="axis" x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}"/><line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}"/>'
    for d in (1, 10, 100, 1000): g += f'<line class="axis" x1="{f(lx(d))}" y1="{y0 + ph}" x2="{f(lx(d))}" y2="{y0 + ph + 4}"/>' + text(lx(d), y0 + ph + 18, f'{d:g}', 'sm', 'middle')
    for v in (.1, 1, 10, 100, 1000):
        if lmin <= np.log10(v) <= lmax + .2: g += f'<line class="axis" x1="{x0 - 4}" y1="{f(ly(v))}" x2="{x0}" y2="{f(ly(v))}"/>' + text(x0 - 7, ly(v) + 4, f'{v:g}', 'sm', 'end')
    g += text(x0 + pw / 2, y0 + ph + 38, 'number of dimensions (log scale)', 'sm', 'middle')
    g += f'<text class="sm" transform="translate({x0 - 44},{y0 + ph / 2}) rotate(-90)" text-anchor="middle">(far − near) / near</text>'
    g += '<g class="p-purple"><path class="ps" d="M' + ' L'.join(f'{f(lx(d))},{f(ly(v))}' for d, v in zip(ds, con)) + '" style="stroke-width:2.6;fill:none"/>' + ''.join(f'<circle class="pd" cx="{f(lx(d))}" cy="{f(ly(v))}" r="4"/>' for d, v in zip(ds, con)) + '</g>'
    g += '<g class="p-purple">' + bold(lx(2) + 10, ly(con[1]) - 6, f'2-D: {con[1]:.0f}×', 'sm pt')
    g += bold(lx(1000) - 4, ly(con[-1]) - 40, f'1000-D: {con[-1]:.2f}×', 'sm pt', 'end') + '</g>'
    # right: distances from one query point to 500 points, as a fraction of the farthest
    hx, hw, hh = 440, 290, 74
    g += bold(hx + hw / 2, 16, 'Distances from one point, ÷ farthest', 'h', 'middle')
    r2 = np.random.default_rng(11); hist = {}
    for i, (d, cls) in enumerate(((2, 'p-teal'), (1000, 'p-orange'))):
        X = r2.uniform(size=(500, d)); q = r2.uniform(size=d)
        dist = np.sqrt(((X - q) ** 2).sum(1)); u = dist / dist.max()
        cnt, _ = np.histogram(u, bins=25, range=(0, 1)); hist[d] = {'near': float(u.min()), 'max_bin': int(cnt.max())}
        by = y0 + 12 + i * (hh + 40) + hh
        g += f'<line class="axis" x1="{hx}" y1="{by}" x2="{hx + hw}" y2="{by}"/>'
        bw = hw / 25; top = cnt.max()
        g += f'<g class="{cls}">' + ''.join(f'<rect class="pf" x="{f(hx + k * bw + .8)}" y="{f(by - c / top * hh)}" width="{f(bw - 1.6)}" height="{f(c / top * hh)}"/>' for k, c in enumerate(cnt) if c) + '</g>'
        g += f'<g class="{cls}">' + bold(hx, by - hh - 4, f'{d}-D: nearest at {u.min():.2f} of the farthest', 'sm pt') + '</g>'
        for t in (0, .5, 1): g += text(hx + t * hw, by + 14, f'{t:g}', 'sm', 'middle')
    g += text(hx + hw / 2, y0 + ph + 38, 'distance ÷ farthest distance', 'sm', 'middle')
    OUT['dims'] = svg((W, H), f'Two panels. Left: a falling curve: for 500 random points in a cube, how much farther the farthest point is than the nearest, relative to the nearest distance, as the number of dimensions grows from 1 to 1000. In 2 dimensions the farthest point is about {con[1]:.0f} times farther than the nearest; in 1000 dimensions all distances are within about {con[-1] * 100:.0f} percent of each other. Right: histograms of the distances from one point to 500 others, divided by the farthest. In 2 dimensions they spread from {hist[2]["near"]:.2f} to 1; in 1000 dimensions they all bunch between {hist[1000]["near"]:.2f} and 1.', g)
    NUM['dims'] = {'d': ds, 'contrast': con, 'hist': hist}

for fn in (idea, params, kindsfig, reach, flow, example, shapes, kdist, density, dims): fn()
OUT['_num'] = NUM
json.dump(OUT, open(os.path.join(HERE, 'fig53.json'), 'w'), indent=0, default=float)
for k in ('idea', 'params', 'kinds', 'example', 'shapes', 'kdist', 'density', 'dims'): print(k, NUM[k])
print({k: len(v) for k, v in OUT.items() if k != '_num'})
