"""Section 5.2 (hierarchical clustering): computed figures.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn python fig52.py
Writes fig52.json (one SVG string per figure, plus _num with every number the section quotes).
Tree heights follow SciPy: single, complete and average heights are distances between clusters; a Ward height is
sqrt(2 * Delta), where Delta is the increase in the within-cluster sum of squares caused by the merge (checked below)."""
import json, os, itertools
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from svgkit import f, arrow, text
from fig51 import Map, box_of, pts, dots, cross, frame, svg, licon, PAL, blobs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}
LINKS = ['single', 'complete', 'average', 'ward']
LNAME = {'single': 'Single', 'complete': 'Complete', 'average': 'Average', 'ward': 'Ward'}

# ------------------------------------------------------------------ helpers
def naive(X, method):
    """Plain agglomerative clustering, written out: returns [(members_a, members_b, height)] in merge order."""
    cl = [[i] for i in range(len(X))]; merges = []
    def dist(A, B):
        D = np.sqrt(((X[A][:, None] - X[B][None]) ** 2).sum(-1))
        if method == 'single': return D.min()
        if method == 'complete': return D.max()
        if method == 'average': return D.mean()
        a, b = X[A].mean(0), X[B].mean(0)
        return np.sqrt(2 * len(A) * len(B) / (len(A) + len(B)) * ((a - b) ** 2).sum())
    while len(cl) > 1:
        best = min(((dist(cl[i], cl[j]), i, j) for i in range(len(cl)) for j in range(i + 1, len(cl))))
        h, i, j = best
        merges.append((cl[i], cl[j], h)); cl = [c for t, c in enumerate(cl) if t not in (i, j)] + [cl[i] + cl[j]]
    return merges
def check_against_scipy(X, method):
    """The naive version and SciPy must give the same heights and the same partition at every k."""
    Z = linkage(X, method); m = naive(X, method)
    assert np.allclose(sorted(Z[:, 2]), sorted(h for _, _, h in m)), method
    return Z
def relabel(lab, order):
    """number clusters by their first leaf in the drawing order, so tree and scatter colors agree"""
    m = {}
    for i in order: m.setdefault(lab[i], len(m))
    return np.array([m[v] for v in lab])
def cut(Z, k):
    order = leaves_list(Z)
    return relabel(fcluster(Z, k, 'maxclust') - 1, order)
def cut_height(Z, k):
    """a height that gives exactly k clusters: midway between the (n-k)th and (n-k+1)th merge"""
    h = np.sort(Z[:, 2]); n = len(h) + 1
    lo = h[n - k - 1] if n - k - 1 >= 0 else 0.0
    hi = h[n - k] if n - k < len(h) else h[-1] * 1.08
    return (lo + hi) / 2
def dendro(Z, x0, y0, w, h, hmax, lab=None, names=None, lw=1.8, fs=12):
    """dendrogram as SVG: leaves at the bottom (y0 + h), height axis upward; links inside one cluster take its color"""
    n = len(Z) + 1; order = leaves_list(Z)
    pos = {int(l): x0 + (i + .5) * w / n for i, l in enumerate(order)}
    hts = {i: 0.0 for i in range(n)}; mem = {i: [i] for i in range(n)}
    Y = lambda v: y0 + h - v / hmax * h
    out = ''
    for t, (a, b, ht, _) in enumerate(Z):
        a, b, node = int(a), int(b), n + t
        pos[node] = (pos[a] + pos[b]) / 2; hts[node] = ht; mem[node] = mem[a] + mem[b]
        d = f'M{f(pos[a])},{f(Y(hts[a]))} V{f(Y(ht))} H{f(pos[b])} V{f(Y(hts[b]))}'
        ls = set(lab[mem[node]].tolist()) if lab is not None else set()
        if len(ls) == 1:
            out += f'<g class="{PAL[ls.pop() % len(PAL)]}"><path class="ps" d="{d}" style="stroke-width:{lw};stroke-linejoin:round"/></g>'
        else:
            out += f'<path d="{d}" style="fill:none;stroke:var(--ink-2);stroke-width:{lw};stroke-linejoin:round"/>'
    if names is not None:
        for l in range(n):
            out += text(pos[l], y0 + h + fs + 3, names[l], 'sm', 'middle', f' style="font-size:{fs}px;font-weight:700"')
    return out, pos, Y
def yaxis(x, y0, h, hmax, ticks, label=None, fmt='{:g}'):
    out = f'<line class="axis" x1="{f(x)}" y1="{f(y0)}" x2="{f(x)}" y2="{f(y0 + h)}"/>'
    for v in ticks:
        yy = y0 + h - v / hmax * h
        out += f'<line class="axis" x1="{f(x - 4)}" y1="{f(yy)}" x2="{f(x)}" y2="{f(yy)}"/>' + text(x - 7, yy + 4, fmt.format(v), 'sm', 'end')
    if label:
        out += f'<text class="sm" transform="translate({f(x - 34)},{f(y0 + h / 2)}) rotate(-90)" text-anchor="middle">{label}</text>'
    return out
def hull(P):
    P = sorted(map(tuple, P))
    if len(P) < 3: return P
    def half(Q):
        H = []
        for p in Q:
            while len(H) >= 2 and (H[-1][0] - H[-2][0]) * (p[1] - H[-2][1]) - (H[-1][1] - H[-2][1]) * (p[0] - H[-2][0]) <= 0: H.pop()
            H.append(p)
        return H
    lo, up = half(P), half(P[::-1])
    return lo[:-1] + up[:-1]
def blob(M, P, cls, pad=14, op=1):
    """a rounded shape around points: their convex hull drawn with a thick round stroke"""
    H = hull(P)
    d = 'M' + ' L'.join(f'{f(M.X(p[0]))},{f(M.Y(p[1]))}' for p in H) + ' z'
    return (f'<g class="{cls}" style="opacity:{op}"><path d="{d}" style="fill:var(--ps);stroke:var(--ps);stroke-width:{2 * pad};stroke-linejoin:round"/></g>')
def labelled(M, X, names, lab=None, r=4.2, dx=8, dy=-7):
    out = pts(M, X, lab, r)
    for p, nm in zip(X, names):
        out += text(M.X(p[0]) + dx, M.Y(p[1]) + dy, nm, 'sm', None, ' style="font-weight:700"')
    return out

# ================================================================== 1. the idea: nested clusters, one tree
def nested():
    rng = np.random.default_rng(21)
    X, _ = blobs(rng, [(0, 0, .42, 10), (0.4, 2.3, .42, 10), (5.6, 0.6, .42, 10), (7.4, 2.6, .42, 10)])
    Z = check_against_scipy(X, 'ward')
    l2, l4 = cut(Z, 2), cut(Z, 4)
    W, H = 640, 270
    M = Map(box_of(X, .12), 8, 8, 330, 254, pad=18)
    g = ''
    # k = 4: soft blobs; k = 2: dashed outlines around them
    small = ''.join(blob(M, X[l4 == j], PAL[j], 13) for j in range(4))
    big = ''
    for j in range(2):
        P = X[l2 == j]; c = P.mean(0); Hh = np.array(hull(P))
        # push every hull vertex 26 px away from the centroid (in pixel space)
        pix = np.c_[[M.X(p[0]) for p in Hh], [M.Y(p[1]) for p in Hh]]; cp = np.array([M.X(c[0]), M.Y(c[1])])
        v = pix - cp; v = v / np.linalg.norm(v, axis=1)[:, None]; pix = pix + 26 * v
        big += '<g class="p-slate"><path d="M' + ' L'.join(f'{f(a)},{f(b)}' for a, b in pix) + ' z" style="fill:none;stroke:var(--pc);stroke-width:1.8;stroke-dasharray:7 5;stroke-linejoin:round"/></g>'
    g += f'<g class="f">{small}</g>' + f'<g class="f">{big}</g>'
    g += pts(M, X, None, 3.2, 'fill:var(--ink);opacity:.8')
    # dendrogram on the right
    hmax = Z[:, 2].max() * 1.06
    tree, pos, Y = dendro(Z, 420, 22, 200, 210, hmax, l4, lw=1.6)
    g += frame(352, 6, 282, 258)
    g += text(493, 22, 'One tree, many cuts', 'h', 'middle')
    g += tree
    h2, h4 = cut_height(Z, 2), cut_height(Z, 4)
    for hh, k, cls in ((h4, 4, 'p-rose'), (h2, 2, 'p-slate')):
        g += f'<g class="f {cls}"><line x1="400" x2="626" y1="{f(Y(hh))}" y2="{f(Y(hh))}" class="ps" style="stroke-width:1.8;stroke-dasharray:6 4"/>'
        g += text(404, Y(hh) - 5, f'cut here: {k} clusters', 'sm pt', None, ' style="font-weight:700"') + '</g>'
    OUT['nested'] = svg((W, H), 'Left: forty points in four tight groups, two on the left and two on the right. Soft colored shapes mark the four groups; dashed outlines mark two larger groups, the left pair and the right pair. Right: the dendrogram of the same points. A cut low in the tree gives the four groups; a cut higher up gives the two larger ones.', g)
    NUM['nested'] = {'n': len(X)}

# ================================================================== 2. divisive | dendrogram | agglomerative (after the deck's slide 29)
def twoways():
    rng = np.random.default_rng(29)
    X, _ = blobs(rng, [(0, 0, .32, 4), (2.6, .3, .32, 4), (1.3, 2.1, .32, 4)])
    Z = check_against_scipy(X, 'ward'); lab = cut(Z, 3)
    W, H = 640, 262
    def cloud(P, L, cx, cy, w, h, cls, pad):
        M = Map(box_of(P, .08), cx - w / 2, cy - h / 2, w, h, pad=pad)
        return blob(M, P, cls, pad) + pts(M, P, L, 3.6)
    def side(x0, title, sub, cls, up):
        g = f'<g class="{cls}"><rect class="pf" x="{x0}" y="4" width="200" height="254" rx="12" style="stroke-width:1.6;fill-opacity:.5"/>'
        g += text(x0 + 100, 28, title, 'pt h', 'middle') + text(x0 + 100, 46, sub, 'sm', 'middle') + '</g>'
        top = cloud(X, lab, x0 + 100, 98, 128, 66, 'p-slate', 12)
        bot = ''.join(cloud(X[lab == j], np.full((lab == j).sum(), j), x0 + 36 + 64 * j, 214, 44, 34, PAL[j], 9) for j in range(3))
        arr = f'<g class="{cls}">'
        for j in range(3):
            xb = x0 + 36 + 64 * j; xt = x0 + 100 + (j - 1) * 30
            arr += arrow(xb, 186, xt, 140, 'ps', 1.8, 8) if up else arrow(xt, 140, xb, 186, 'ps', 1.8, 8)
        arr += '</g>'
        return g + (top + arr + bot if not up else bot + arr + top)
    g = side(4, 'Divisive', 'top-down: split', 'p-orange', False)
    mid = frame(212, 4, 216, 254) + text(320, 26, 'The tree they share', 'h', 'middle')
    hmax = Z[:, 2].max() * 1.08
    tree, pos, Y = dendro(Z, 224, 40, 192, 148, hmax, lab, None, lw=2)
    leaves = ''.join(f'<g class="{PAL[lab[l]]}"><circle class="pd" cx="{f(pos[l])}" cy="{f(40 + 148 + 9)}" r="3.6"/></g>' for l in range(len(X)))
    hc = cut_height(Z, 3)
    cutg = f'<g class="p-rose"><line class="ps" x1="218" x2="422" y1="{f(Y(hc))}" y2="{f(Y(hc))}" style="stroke-width:2;stroke-dasharray:6 4"/>' + text(420, Y(hc) - 6, 'cut: 3 clusters', 'sm pt', 'end', ' style="font-weight:700;paint-order:stroke;stroke:var(--surface);stroke-width:5px;stroke-linejoin:round"') + '</g>'
    mid += tree + leaves + cutg + text(320, 226, 'A cut at one height', 'sm', 'middle') + text(320, 242, 'gives the clusters.', 'sm', 'middle')
    g += f'<g class="f">{mid}</g>'
    g += f'<g class="f">{side(436, "Agglomerative", "bottom-up: merge", "p-blue", True)}</g>'
    OUT['twoways'] = svg((W, H), 'Three panels with the same twelve points in three groups. Left, divisive, top-down: one cloud holding all points, with arrows down to three small clouds, one per group. Middle: the dendrogram of the twelve points with a dashed cut that crosses three branches, one per group. Right, agglomerative, bottom-up: the three small clouds with arrows up to the one big cloud.', g)

# ================================================================== 3. the algorithm as a loop
def flow():
    W, H = 640, 200
    boxes = [('p-slate', 'data', 'Start', 'every point is', 'its own cluster'),
             ('p-blue', 'quest', '1. Find', 'the two closest', 'clusters'),
             ('p-teal', 'graph', '2. Merge', 'them; record the', 'height (distance)'),
             ('p-purple', 'iter', '3. Update', 'distances to the', 'new cluster')]
    g = ''
    bw, bh, y = 136, 92, 14
    for i, (cls, icn, t, a, b) in enumerate(boxes):
        x = 6 + i * (bw + 22)
        gg = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{bw}" height="{bh}" rx="12" style="stroke-width:1.6"/>' + licon(icn, x + 10, y + 10, 22)
        gg += text(x + 38, y + 27, t, 'pt h') + text(x + 12, y + 57, a, 'sm') + text(x + 12, y + 75, b, 'sm') + '</g>'
        if i: gg = f'<g class="p-slate">{arrow(x - 20, y + bh / 2, x - 3, y + bh / 2, "ps", 2)}</g>' + gg
        g += f'<g class="f">{gg}</g>' if i else gg
    # loop back and stop test
    xl = 6 + 3 * (bw + 22) + bw / 2; xr = 6 + 1 * (bw + 22) + bw / 2
    loop = f'<g class="p-gold"><path class="ps" d="M{f(xl)},{y + bh} V{y + bh + 34} H{f(xr)} V{y + bh + 10}" style="stroke-width:2"/>'
    loop += f'<path class="pd" d="M{f(xr)},{y + bh + 2} l-6,10 h12 z"/>'
    loop += text((xl + xr) / 2, y + bh + 28, 'more than one cluster left? repeat', 'sm pt', 'middle', ' style="font-weight:700"') + '</g>'
    stop = f'<g class="p-green"><rect class="pf" x="160" y="{y + bh + 48}" width="320" height="34" rx="17" style="stroke-width:1.6"/>'
    stop += text(320, y + bh + 70, 'one cluster left: stop. The record is the dendrogram.', 'sm pt', 'middle', ' style="font-weight:700"') + '</g>'
    g += f'<g class="f">{loop}{stop}</g>'
    OUT['flow'] = svg((W, H), 'Flowchart of agglomerative clustering. Start: every point is its own cluster. Step 1: find the two closest clusters. Step 2: merge them and record the height, their distance. Step 3: update the distances to the new cluster. An arrow loops back to step 1 while more than one cluster is left. When one cluster is left, stop: the record of merges is the dendrogram.', g)

# ================================================================== 4. anatomy of a dendrogram
ANAT = np.array([[1.0, 1.2], [2.0, 0.9], [1.3, 2.5], [5.2, 5.0], [6.0, 5.6], [6.9, 4.8], [5.8, 1.6]])
ANAT_N = list('ABCDEFG')
def anatomy():
    X = ANAT
    Z = check_against_scipy(X, 'average')
    lab = cut(Z, 3)
    W, H = 640, 280
    M = Map([0.2, 7.7, 0.2, 6.3], 6, 20, 270, 250, pad=10)
    g = frame(6, 20, 270, 250) + text(141, 14, 'Seven points', 'h', 'middle')
    g += labelled(M, X, ANAT_N, None, 4.6)
    g += f'<g class="f">{pts(M, X, lab, 4.6)}</g>'
    hmax = 5.0
    tree, pos, Y = dendro(Z, 360, 30, 230, 200, hmax, None, ANAT_N, lw=2)
    g += yaxis(350, 30, 200, hmax, [0, 1, 2, 3, 4, 5], 'merge height (distance)')
    g += tree
    # annotate the first merge
    a, b, h1, _ = Z[0]
    xm = (pos[int(a)] + pos[int(b)]) / 2
    g += f'<g class="p-blue">' + arrow(xm + 46, Y(h1) - 30, xm + 6, Y(h1) - 3, 'ps', 1.6, 7) + text(xm + 48, Y(h1) - 34, f'first merge: {ANAT_N[int(a)]}+{ANAT_N[int(b)]} at {h1:.2f}', 'sm pt', None, ' style="font-weight:700"') + '</g>'
    hc = cut_height(Z, 3)
    tree_col, _, _ = dendro(Z, 360, 30, 230, 200, hmax, lab, None, lw=2.4)
    cutg = f'<g class="p-rose"><line class="ps" x1="352" x2="600" y1="{f(Y(hc))}" y2="{f(Y(hc))}" style="stroke-width:2;stroke-dasharray:6 4"/>'
    cutg += text(598, Y(hc) - 6, 'cut: 3 branches', 'sm pt', 'end', ' style="font-weight:700"') + '</g>'
    g += f'<g class="f">{tree_col}{cutg}</g>'
    OUT['anatomy'] = svg((W, H), 'Left: seven labeled points A to G. A, B and C sit together at the lower left, D, E and F at the upper right, and G alone at the lower right. Right: their dendrogram with average linkage, leaves A to G at the bottom and merge height on the vertical axis. The first merge, of two nearby points, is marked. A dashed horizontal cut crosses three branches; the points take three colors: A, B, C; D, E, F; and G.', g)
    NUM['anatomy'] = {'merges': [[ANAT_N[int(a)] if a < 7 else int(a), ANAT_N[int(b)] if b < 7 else int(b), round(float(h), 2)] for a, b, h, _ in Z],
                      'h1': float(h1), 'first': ANAT_N[int(a)] + ' and ' + ANAT_N[int(b)], 'groups': [''.join(ANAT_N[i] for i in range(7) if lab[i] == j) for j in range(3)]}

# ================================================================== 5. the four linkages on two clusters
def linkfig():
    A = np.array([[0.6, 1.0], [1.4, 1.8], [1.0, 0.2], [0.2, 2.0]])
    B = np.array([[3.6, 1.4], [4.6, 2.2], [4.2, 0.4], [5.2, 1.2]])
    D = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
    i1, j1 = np.unravel_index(D.argmin(), D.shape); i2, j2 = np.unravel_index(D.argmax(), D.shape)
    muA, muB = A.mean(0), B.mean(0)
    delta = len(A) * len(B) / (len(A) + len(B)) * ((muA - muB) ** 2).sum()
    cen = float(np.sqrt(((muA - muB) ** 2).sum()))
    vals = {'single': D.min(), 'complete': D.max(), 'average': D.mean(), 'centroid': cen, 'ward': delta}
    assert abs(delta - len(A) * len(B) / (len(A) + len(B)) * cen ** 2) < 1e-9
    assert abs(linkage(np.vstack([A, B]), 'centroid')[-1, 2] - cen) < 1e-9   # SciPy's last centroid merge joins A and B
    # check Delta against its definition: W(A u B) - W(A) - W(B)
    Wf = lambda P: ((P - P.mean(0)) ** 2).sum()
    assert abs(Wf(np.vstack([A, B])) - Wf(A) - Wf(B) - delta) < 1e-9
    W, H = 640, 236
    g = ''
    names = [('single', 'Single', 'closest pair', 'p-blue'), ('complete', 'Complete', 'farthest pair', 'p-orange'),
             ('average', 'Average', 'mean of 16 pairs', 'p-teal'), ('centroid', 'Centroid', 'between the means', 'p-gold'),
             ('ward', 'Ward', 'added spread', 'p-purple')]
    PW = 124
    for c, (key, nm, sub, cls) in enumerate(names):
        x0 = 4 + c * (PW + 4)
        M = Map([-0.3, 5.7, -0.4, 2.7], x0, 58, PW, 118, pad=5)
        gg = frame(x0, 4, PW, 228) + f'<g class="{cls}">' + text(x0 + PW / 2, 26, nm, 'pt h', 'middle') + text(x0 + PW / 2, 44, sub, 'sm', 'middle') + '</g>'
        if key == 'average':
            gg += '<g style="opacity:.35">' + ''.join(f'<line x1="{f(M.X(a[0]))}" y1="{f(M.Y(a[1]))}" x2="{f(M.X(b[0]))}" y2="{f(M.Y(b[1]))}" style="stroke:var(--p-teal);stroke-width:1"/>' for a in A for b in B) + '</g>'
        if key in ('single', 'complete'):
            a, b = (A[i1], B[j1]) if key == 'single' else (A[i2], B[j2])
            gg += f'<g class="{cls}"><line class="ps" x1="{f(M.X(a[0]))}" y1="{f(M.Y(a[1]))}" x2="{f(M.X(b[0]))}" y2="{f(M.Y(b[1]))}" style="stroke-width:2.4"/></g>'
        gg += pts(M, A, np.zeros(4, int), 3.8).replace('p-blue', 'p-slate') + pts(M, B, np.ones(4, int), 3.8).replace('p-orange', 'p-rose')
        if key == 'centroid':
            gg += f'<g class="{cls}"><line class="ps" x1="{f(M.X(muA[0]))}" y1="{f(M.Y(muA[1]))}" x2="{f(M.X(muB[0]))}" y2="{f(M.Y(muB[1]))}" style="stroke-width:2.4"/></g>'
            gg += cross(M.X(muA[0]), M.Y(muA[1]), 5, 'p-slate', 2.6) + cross(M.X(muB[0]), M.Y(muB[1]), 5, 'p-rose', 2.6)
        if key == 'ward':
            mu = np.vstack([A, B]).mean(0)
            gg += cross(M.X(muA[0]), M.Y(muA[1]), 5, 'p-slate', 2.6) + cross(M.X(muB[0]), M.Y(muB[1]), 5, 'p-rose', 2.6)
            gg += '<g class="p-purple" style="opacity:.6">' + ''.join(f'<line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(mu[0]))}" y2="{f(M.Y(mu[1]))}" style="stroke-width:1"/>' for p in np.vstack([A, B])) + '</g>'
            gg += cross(M.X(mu[0]), M.Y(mu[1]), 6, 'p-purple', 3)
        v = vals[key]
        lbl = f'distance {v:.2f}' if key != 'ward' else f'Δ = {v:.2f}'
        gg += f'<g class="{cls}">' + text(x0 + PW / 2, 200, lbl, 'pt h', 'middle') + '</g>'
        if key == 'ward': gg += text(x0 + PW / 2, 220, f'height √(2Δ) = {np.sqrt(2 * v):.2f}', 'sm', 'middle')
        g += f'<g class="f">{gg}</g>' if c else gg
    OUT['linkage'] = svg((W, H), 'The same two clusters of four points, shown five times. Single linkage joins the closest pair with a line, complete linkage the farthest pair, average linkage draws all sixteen pair lines, centroid linkage joins the two centroids, and Ward marks both centroids and the centroid of the merged cluster with lines from every point to it. Each panel prints its value.', g)
    NUM['linkage'] = {k: float(v) for k, v in vals.items()}; NUM['linkage']['ward_h'] = float(np.sqrt(2 * delta))

# ================================================================== 6. worked example: five points on a line
def example():
    names = 'ABCDE'
    def run(P, method):
        cl = [[i] for i in range(5)]; steps = []
        while len(cl) > 1:
            cand = []
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    D = [abs(P[a] - P[b]) for a in cl[i] for b in cl[j]]
                    cand.append(((min(D) if method == 'single' else max(D)), i, j))
            cand.sort();
            if len(cand) > 1 and abs(cand[0][0] - cand[1][0]) < 1e-9: return None   # a tie: ambiguous by hand
            h, i, j = cand[0]
            steps.append((sorted(cl[i]), sorted(cl[j]), h))
            cl = [c for t, c in enumerate(cl) if t not in (i, j)] + [sorted(cl[i] + cl[j])]
        return steps
    found = None
    for P in itertools.combinations(range(0, 13), 5):
        if P[0] != 0: continue
        s, c = run(P, 'single'), run(P, 'complete')
        if not s or not c: continue
        sets = lambda st: {tuple(sorted(a + b)) for a, b, _ in st}
        if sets(s) != sets(c) and max(h for *_, h in s) <= 6:
            found = (P, s, c); break
    P, s, c = found
    # SciPy agrees
    for m, st in (('single', s), ('complete', c)):
        Z = linkage(np.array(P, float)[:, None], m)
        assert np.allclose(sorted(Z[:, 2]), sorted(h for *_, h in st))
    nm = lambda idx: ''.join(names[i] for i in idx)
    NUM['example'] = {'P': list(P), 'single': [[nm(a), nm(b), h] for a, b, h in s], 'complete': [[nm(a), nm(b), h] for a, b, h in c]}
    # the two trees side by side
    W, H = 640, 190
    g = ''
    for col, (key, st, cls) in enumerate((('single', s, 'p-blue'), ('complete', c, 'p-orange'))):
        Z = linkage(np.array(P, float)[:, None], key)
        x0 = 8 + col * 320
        hmax = max(Z[:, 2]) * 1.1
        tree, pos, Y = dendro(Z, x0 + 50, 34, 240, 120, hmax, None, list(names), lw=2.2)
        g += f'<g class="{cls}">' + text(x0 + 170, 18, LNAME[key] + ' linkage', 'pt h', 'middle') + '</g>'
        g += yaxis(x0 + 42, 34, 120, hmax, sorted(set(int(v) for v in Z[:, 2])), None)
        g += f'<g class="{cls}">' + tree.replace('stroke:var(--ink-2)', 'stroke:var(--pc)') + '</g>'
    OUT['extrees'] = svg((W, H), 'Two dendrograms of the same five points, A to E. Left, single linkage; right, complete linkage. The trees have different shapes and different merge heights.', g, 'fig')

# ================================================================== 7. one data set, four trees, next to the five rules (after the deck's slide 38)
def rule_icon(key, x, y, w=62, h=34):
    """two small clusters in circles, with the pair (or means) the rule looks at"""
    A = [(x + 10, y + 12), (x + 17, y + 23), (x + 6, y + 24)]; B = [(x + w - 16, y + 10), (x + w - 8, y + 19), (x + w - 17, y + 25)]
    cA, cB = (x + 11, y + 19.7), (x + w - 13.7, y + 18)
    o = f'<circle cx="{f(cA[0])}" cy="{f(cA[1])}" r="13" style="fill:none;stroke:var(--ink-2);stroke-width:1"/><circle cx="{f(cB[0])}" cy="{f(cB[1])}" r="13" style="fill:none;stroke:var(--ink-2);stroke-width:1"/>'
    L = lambda p, q, wd=1.6, op=1: f'<line class="ps" x1="{f(p[0])}" y1="{f(p[1])}" x2="{f(q[0])}" y2="{f(q[1])}" style="stroke-width:{wd};opacity:{op}"/>'
    if key == 'single': o += L(A[1], B[2])
    if key == 'complete': o += L(A[2], B[0])
    if key == 'average': o += ''.join(L(p, q, 1, .6) for p in A for q in B)
    if key == 'centroid': o += L(cA, cB)
    if key == 'ward':
        m = ((cA[0] + cB[0]) / 2, (cA[1] + cB[1]) / 2)
        o += ''.join(L(p, m, 1, .7) for p in A + B)
    o += ''.join(f'<circle cx="{f(p[0])}" cy="{f(p[1])}" r="2.6" style="fill:var(--p-slate)"/>' for p in A)
    o += ''.join(f'<circle cx="{f(p[0])}" cy="{f(p[1])}" r="2.6" style="fill:var(--p-rose)"/>' for p in B)
    if key in ('centroid', 'ward'): o += cross(cA[0], cA[1], 3, 'p-slate', 1.6) + cross(cB[0], cB[1], 3, 'p-rose', 1.6)
    if key == 'ward': o += cross(m[0], m[1], 3.4, 'p-purple', 1.8)
    return o
RULES = [('single', 'Single', 'min ‖a − b‖ over pairs', 'p-blue'), ('complete', 'Complete', 'max ‖a − b‖ over pairs', 'p-orange'),
         ('average', 'Average', 'mean ‖a − b‖ over all pairs', 'p-teal'), ('centroid', 'Centroid', 'distance between the means', 'p-gold'),
         ('ward', 'Ward', 'least added WCSS', 'p-purple')]
def fourtrees():
    rng = np.random.default_rng(5)
    X, _ = blobs(rng, [(0, 0, .5, 4), (3.2, .4, .5, 4), (1.4, 3.0, .9, 4)])
    W, H = 640, 300
    g = ''
    for c, key in enumerate(LINKS):
        Z = check_against_scipy(X, key)
        lab = cut(Z, 3)
        x0, y0 = 2 + (c % 2) * 198, 2 + (c // 2) * 150
        hmax = Z[:, 2].max() * 1.08
        tree, pos, Y = dendro(Z, x0 + 34, y0 + 26, 154, 96, hmax, lab, [str(i) for i in range(12)], lw=1.7, fs=9)
        top = float(Z[:, 2].max())
        g += f'<g class="f">' + frame(x0, y0, 192, 144) + text(x0 + 111, y0 + 18, LNAME[key], 'h', 'middle') + yaxis(x0 + 30, y0 + 26, 96, hmax, [0, round(top, 1)], None) + tree + '</g>'
        NUM.setdefault('fourtrees', {})[key] = top
    for r, (key, nm, rule, cls) in enumerate(RULES):
        y = 2 + r * 60
        g += f'<g class="{cls}"><rect class="pf" x="402" y="{y}" width="236" height="54" rx="9" style="stroke-width:1.3"/>' + text(412, y + 22, nm, 'pt h') + '</g>'
        g += text(412, y + 42, rule, 'sm') + f'<g class="{cls}">{rule_icon(key, 568, y + 6)}</g>'
    OUT['fourtrees'] = svg((W, H), 'Left: four dendrograms of the same twelve points, one per linkage: single, complete, average and Ward. Leaves are numbered 0 to 11, and each tree is colored by its cut into three clusters. Single linkage has low, chained merges; Ward has a tall top merge. Right: five cards, one per linkage rule, each with a small picture of two clusters and the pair or the means the rule measures: single, the closest pair; complete, the farthest pair; average, all pairs; centroid, the two means; Ward, the spread around the merged mean.', g, 'fig big xl')

# ================================================================== 7b. centroid linkage can merge lower than the merge before it
def inversion():
    X = np.array([[0, 0], [1, 0], [0.5, 0.9]])
    Z = linkage(X, 'centroid')
    h1, h2 = float(Z[0, 2]), float(Z[1, 2])
    assert h2 < h1 and abs(h1 - 1) < 1e-12 and abs(h2 - 0.9) < 1e-12
    Zc = linkage(X, 'complete'); assert Zc[1, 2] > Zc[0, 2]
    W, H = 640, 200
    M = Map([-0.25, 1.25, -0.3, 1.1], 6, 6, 260, 188, pad=12)
    g = frame(6, 6, 260, 188)
    mid = X[:2].mean(0)
    g += '<g class="p-gold">' + f'<line class="ps" x1="{f(M.X(0))}" y1="{f(M.Y(0))}" x2="{f(M.X(1))}" y2="{f(M.Y(0))}" style="stroke-width:2"/>'
    g += f'<line class="ps" x1="{f(M.X(mid[0]))}" y1="{f(M.Y(mid[1]))}" x2="{f(M.X(.5))}" y2="{f(M.Y(.9))}" style="stroke-width:2;stroke-dasharray:5 4"/>'
    g += text(M.X(.5), M.Y(0) + 20, f'A to B: {h1:g}', 'sm pt', 'middle', ' style="font-weight:700"') + text(M.X(.5) + 8, M.Y(.45), f'C to the mean of A, B: {h2:g}', 'sm pt', None, ' style="font-weight:700"') + '</g>'
    g += labelled(M, X, ['A', 'B', 'C'], None, 5, -14, -8) + cross(M.X(mid[0]), M.Y(mid[1]), 5, 'p-gold', 2.4)
    # the tree: A, B joined at 1; C joins at 0.9, below the bar it attaches to
    Y = lambda v: 160 - v / 1.2 * 130
    xa, xb, xc = 360, 430, 520; xm = (xa + xb) / 2
    g += f'<path d="M{xa},160 V{f(Y(h1))} H{xb} V160" style="fill:none;stroke:var(--ink-2);stroke-width:2.2"/>'
    g += f'<g class="p-rose"><path class="ps" d="M{xm},{f(Y(h1))} V{f(Y(h2))} H{xc} V160" style="stroke-width:2.4"/></g>'
    g += yaxis(330, Y(1.2), 130, 1.2, [0, 0.5, 0.9, 1.0], 'merge height', '{:g}')
    for x, nm in ((xa, 'A'), (xb, 'B'), (xc, 'C')): g += text(x, 178, nm, 'sm', 'middle', ' style="font-weight:700"')
    g += '<g class="p-rose">' + text(xc + 8, Y(h2) - 8, 'second merge sits', 'sm pt', None, ' style="font-weight:700"') + text(xc + 8, Y(h2) + 8, 'below the first', 'sm pt', None, ' style="font-weight:700"') + '</g>'
    OUT['inversion'] = svg((W, H), f'Left: three points. A and B are {h1:g} apart; C sits above their midpoint, {h2:g} from it. Right: the centroid-linkage dendrogram. A and B merge at height {h1:g}; C then joins at height {h2:g}, so the second bar is drawn below the first: an inversion.', g, 'fig')
    NUM['inversion'] = {'h1': h1, 'h2': h2}

# ================================================================== 8. four linkages on the data sets of the 5.1 comparison grid
def linkgrid():
    from sklearn import datasets, cluster
    from sklearn.preprocessing import StandardScaler
    n = 180
    sets = []   # the same four data sets, sizes and seeds as the grid in Section 5.1
    X, _ = datasets.make_blobs(n_samples=n, cluster_std=[1.0, 2.5, 0.5], random_state=170); sets.append(('Uneven spread', X, 3))
    X, _ = datasets.make_blobs(n_samples=n, random_state=170); X = X @ np.array([[0.6, -0.6], [-0.4, 0.8]]); sets.append(('Stretched', X, 3))
    X, _ = datasets.make_moons(n_samples=n, noise=.06, random_state=1); sets.append(('Moons', X, 2))
    X, _ = datasets.make_circles(n_samples=n, factor=.45, noise=.05, random_state=1); sets.append(('Rings', X, 2))
    W = 640; cw, chh, top, left = 146, 96, 26, 56
    H = top + 4 * (chh + 6) + 4
    body = ''
    for c, key in enumerate(LINKS):
        x = left + c * (cw + 4)
        body += text(x + cw / 2, 18, LNAME[key] + ' linkage', 'h', 'middle')
    ok = {}
    for r, (nm, X, k) in enumerate(sets):
        X = StandardScaler().fit_transform(X)
        y0 = top + r * (chh + 6)
        body += f'<text class="sm" transform="translate({left - 10},{y0 + chh / 2}) rotate(-90)" text-anchor="middle" style="font-weight:700">{nm}</text>'
        cell = ''
        for c, key in enumerate(LINKS):
            lab = cluster.AgglomerativeClustering(n_clusters=k, linkage=key).fit_predict(X)
            # how many points the largest cluster holds: a single-linkage failure puts almost everything in one cluster
            ok[(nm, key)] = int(np.bincount(lab).max())
            x = left + c * (cw + 4)
            M = Map(box_of(X, .05), x, y0, cw, chh, pad=5)
            ids = sorted(set(lab.tolist()), key=lambda j: -(lab == j).sum())
            rel = np.full(len(lab), -1)
            for t, j in enumerate(ids): rel[lab == j] = t
            cell += frame(x, y0, cw, chh) + dots(M, X, rel, 1.7)
        body += f'<g class="f">{cell}</g>'
    OUT['linkgrid'] = svg((W, H), 'A grid of small scatter plots. Columns: single, complete, average and Ward linkage. Rows: three blobs of uneven spread, three stretched blobs, two moons and two rings. Single linkage follows the moons and the rings but puts almost all of the blob data into one cluster; Ward, average and complete find compact blobs but cut the moons and the rings.', body, 'fig big xl')
    NUM['linkgrid'] = {f'{a}|{b}': v for (a, b), v in ok.items()}

# ================================================================== 9. Ward: worked numbers for one merge
def ward():
    A = np.array([[0, 0], [2, 0]], float); B = np.array([[5, 0], [5, 2], [8, 1]], float)
    Wf = lambda P: float(((P - P.mean(0)) ** 2).sum())
    muA, muB, U = A.mean(0), B.mean(0), np.vstack([A, B])
    dl = len(A) * len(B) / (len(A) + len(B)) * float(((muA - muB) ** 2).sum())
    NUM['ward'] = {'WA': Wf(A), 'WB': Wf(B), 'WU': Wf(U), 'muA': muA.tolist(), 'muB': muB.tolist(), 'muU': U.mean(0).tolist(),
                   'sq': float(((muA - muB) ** 2).sum()), 'frac': len(A) * len(B) / (len(A) + len(B)), 'delta': dl, 'h': float(np.sqrt(2 * dl))}
    assert abs(Wf(U) - Wf(A) - Wf(B) - dl) < 1e-9
    W, H = 640, 200
    M = Map([-0.8, 8.8, -0.9, 2.9], 6, 6, 330, 188, pad=8)
    g = frame(6, 6, 330, 188)
    g += '<g class="p-slate" style="opacity:.55">' + ''.join(f'<line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(muA[0]))}" y2="{f(M.Y(muA[1]))}" style="stroke-width:1.2"/>' for p in A) + '</g>'
    g += '<g class="p-rose" style="opacity:.55">' + ''.join(f'<line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(muB[0]))}" y2="{f(M.Y(muB[1]))}" style="stroke-width:1.2"/>' for p in B) + '</g>'
    g += pts(M, A, np.zeros(2, int), 4.5).replace('p-blue', 'p-slate') + pts(M, B, np.ones(3, int), 4.5).replace('p-orange', 'p-rose')
    g += cross(M.X(muA[0]), M.Y(muA[1]), 6, 'p-slate', 3) + cross(M.X(muB[0]), M.Y(muB[1]), 6, 'p-rose', 3)
    mu = U.mean(0)
    after = '<g class="p-purple" style="opacity:.6">' + ''.join(f'<line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(mu[0]))}" y2="{f(M.Y(mu[1]))}" style="stroke-width:1.2;stroke-dasharray:4 3"/>' for p in U) + '</g>'
    after += cross(M.X(mu[0]), M.Y(mu[1]), 7, 'p-purple', 3.2)
    g += f'<g class="f">{after}</g>'
    g += text(M.X(1), M.Y(0) + 24, 'A', 'h', 'middle') + text(M.X(6), M.Y(0) + 24, 'B', 'h', 'middle')
    n = NUM['ward']
    r = f'<g class="p-slate">' + text(356, 34, f'W(A) = {n["WA"]:g}', 'pt h') + '</g>' + f'<g class="p-rose">' + text(356, 58, f'W(B) = {n["WB"]:g}', 'pt h') + '</g>'
    r += f'<g class="f p-purple">' + text(356, 92, f'W(A ∪ B) = {n["WU"]:g}', 'pt h') + text(356, 116, f'Δ = {n["WU"]:g} − {n["WA"]:g} − {n["WB"]:g} = {dl:g}', 'pt h') + '</g>'
    r += '<g class="f">' + text(356, 152, f'Shortcut: (2·3 / 5) × {n["sq"]:g} = {dl:g}', 'h') + text(356, 174, f'SciPy height: √(2Δ) = {np.sqrt(2 * dl):.2f}', 'sm') + '</g>'
    OUT['ward'] = svg((W, H), f'Two clusters: A with two points and its centroid, B with three points and its centroid. After merging, dashed lines run from all five points to the new centroid. Text: W(A) = {n["WA"]:g}, W(B) = {n["WB"]:g}, W(A union B) = {n["WU"]:g}, so the merge cost is {dl:g}; the shortcut formula gives the same value; SciPy would draw the merge at height {np.sqrt(2 * dl):.2f}.', g + r)

# ================================================================== 10. choosing the cut: the largest gap
def gap():
    rng = np.random.default_rng(8)
    X, _ = blobs(rng, [(0, 0, .55, 12), (4.2, .8, .6, 10), (1.8, 4.4, .55, 9)])
    Z = check_against_scipy(X, 'ward')
    h = np.sort(Z[:, 2]); n = len(X)
    # the cut that gives k clusters lies between merge heights h[n-k-1] and h[n-k] (sorted ascending): that stretch is its gap
    G = [(float(h[n - k] - h[n - k - 1]), k) for k in range(2, 8)]
    best = max(G)
    lab = cut(Z, best[1])
    W, H = 640, 270
    hmax = h[-1] * 1.06
    tree, pos, Y = dendro(Z, 70, 20, 380, 210, hmax, lab, lw=1.5)
    g = yaxis(62, 20, 210, hmax, [0, 2, 4, 6, 8, 10, 12], 'merge height', '{:g}') if hmax > 12 else yaxis(62, 20, 210, hmax, list(range(0, int(hmax) + 1, 2)), 'merge height')
    lo, hi = h[n - best[1] - 1], h[n - best[1]]
    band = f'<g class="f p-gold"><rect x="66" y="{f(Y(hi))}" width="392" height="{f(Y(lo) - Y(hi))}" style="fill:var(--ps);stroke:none"/>'
    band += f'<line class="ps" x1="66" x2="458" y1="{f(Y((lo + hi) / 2))}" y2="{f(Y((lo + hi) / 2))}" style="stroke-width:2;stroke-dasharray:6 4"/></g>'
    g += band + tree
    r = '<g class="f">' + text(474, 60, 'Read the heights', 'h') + text(474, 80, 'from the top down. The', 'sm') + text(474, 98, 'longest stretch with no', 'sm') + text(474, 116, 'merge (shaded) is the', 'sm') + text(474, 134, 'safest place to cut.', 'sm') + '</g>'
    r += f'<g class="f p-gold">' + text(474, 170, f'Largest gap: {best[0]:.1f}', 'pt h') + text(474, 192, f'Cut there: k = {best[1]}', 'pt h') + '</g>'
    OUT['gap'] = svg((W, H), f'The Ward dendrogram of thirty-one points in three groups. A shaded horizontal band marks the longest stretch of height with no merge, between {lo:.1f} and {hi:.1f}. A dashed cut in its middle crosses {best[1]} branches, colored as {best[1]} clusters. Text: read the heights from the top down; the longest stretch with no merge is the safest place to cut.', g + r)
    NUM['gap'] = {'n': n, 'k': best[1], 'gap': best[0], 'lo': float(lo), 'hi': float(hi), 'gaps': G}

# ================================================================== 11. cost: memory of the distance matrix
def cost():
    ns = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]
    mat = [n * (n - 1) // 2 * 8 for n in ns]           # condensed matrix, 8-byte floats
    dat = [n * 10 * 8 for n in ns]                      # the data itself with d = 10 features (what k-means needs)
    def human(b):
        for u, s in ((1e12, 'TB'), (1e9, 'GB'), (1e6, 'MB'), (1e3, 'kB')):
            if b >= u: return f'{b / u:.0f} {s}' if b / u >= 10 else f'{b / u:.1f} {s}'.replace('.0 ', ' ')
        return f'{b} B'
    NUM['cost'] = {'ns': ns, 'mat': [human(b) for b in mat], 'dat': [human(b) for b in dat]}
    W, H = 640, 230
    lo, hi = 4, 13   # log10 bytes axis
    X = lambda b: 150 + (np.log10(b) - lo) / (hi - lo) * 470
    g = ''
    for v, s in ((1e6, '1 MB'), (1e9, '1 GB'), (1e12, '1 TB')):
        g += f'<line x1="{f(X(v))}" x2="{f(X(v))}" y1="22" y2="214" style="stroke:var(--line);stroke-width:1;stroke-dasharray:3 3"/>' + text(X(v), 14, s, 'sm', 'middle')
    for i, n in enumerate(ns):
        y = 30 + i * 48
        g += text(140, y + 22, f'n = {n:,}', 'h', 'end')
        row = f'<g class="p-teal"><rect class="pd" x="150" y="{y + 4}" width="{f(X(dat[i]) - 150)}" height="14" rx="3"/>' + text(X(dat[i]) + 6, y + 16, human(dat[i]), 'sm pt', None, ' style="font-weight:700"') + '</g>'
        row += f'<g class="p-rose"><rect class="pd" x="150" y="{y + 22}" width="{f(X(mat[i]) - 150)}" height="14" rx="3"/>' + text(min(X(mat[i]) + 6, 560), y + 34, human(mat[i]), 'sm pt', None, ' style="font-weight:700"') + '</g>'
        g += f'<g class="f">{row}</g>' if i else row
    g += '<g class="p-teal">' + f'<rect class="pd" x="150" y="218" width="12" height="10" rx="2"/>' + text(168, 227, 'the data, 10 features (what k-means stores)', 'sm') + '</g>'
    g += '<g class="p-rose">' + f'<rect class="pd" x="410" y="218" width="12" height="10" rx="2"/>' + text(428, 227, 'all pairwise distances', 'sm') + '</g>'
    OUT['cost'] = svg((W, H), 'Bar chart on a logarithmic scale of memory against the number of points n, from one thousand to one million. For each n, a short bar shows the memory of the data itself with ten features, and a long bar shows the memory of all pairwise distances: ' + ', '.join(f'{human(m)} for n = {n:,}' for n, m in zip(ns, mat)) + '.', g)

for fn in (nested, twoways, flow, anatomy, linkfig, example, fourtrees, inversion, linkgrid, ward, gap, cost): fn()
OUT['_num'] = json.loads(json.dumps(NUM, default=float))
json.dump(OUT, open(os.path.join(HERE, 'fig52.json'), 'w'), indent=0)
for k, v in NUM.items(): print(k, v)
print({k: len(v) for k, v in OUT.items()})
