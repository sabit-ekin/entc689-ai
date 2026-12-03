"""Section 5.1 (k-means clustering): computed figures.
    cd tools/figures && uv run --with numpy --with scikit-learn python fig51.py
Writes fig51.json (one SVG string per figure) and prints every number the section text quotes."""
import json, math, re, os
import numpy as np
from svgkit import f, arrow, text, tex

HERE = os.path.dirname(os.path.abspath(__file__))
ICONS = dict((k, v) for k, v in re.findall(r"\['([a-z0-9]+)', '[^']+', '(<[^']*)'", open(os.path.join(HERE, '../../site/js/icons-data.js')).read()))
def licon(key, x, y, s=26, inv=False):
    return f'<svg class="licon{" inv" if inv else ""}" x="{f(x)}" y="{f(y)}" width="{s}" height="{s}" viewBox="0 0 24 24" aria-hidden="true">{ICONS[key]}</svg>'

PAL = ['p-blue', 'p-orange', 'p-teal', 'p-purple', 'p-gold', 'p-green', 'p-rose']
OUT, NUM = {}, {}

# ------------------------------------------------------------------ k-means helpers
def lloyd(X, C, max_iter=100):
    C = C.astype(float).copy(); hist = [C.copy()]; lab = None
    for _ in range(max_iter):
        D = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = D.argmin(1)
        if lab is not None and np.array_equal(new, lab): break
        lab = new
        for j in range(len(C)):
            if np.any(lab == j): C[j] = X[lab == j].mean(0)
        hist.append(C.copy())
    return lab, C, hist
def wcss(X, lab, C): return float(((X - C[lab]) ** 2).sum())
def kpp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    while len(C) < k:
        D = ((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1).min(1)
        C.append(X[rng.choice(len(X), p=D / D.sum())])
    return np.array(C)
def rand_init(X, k, rng): return X[rng.choice(len(X), k, replace=False)]

class Map:
    """world box -> panel pixels (isotropic unless iso=False)"""
    def __init__(s, box, x0, y0, w, h, iso=True, pad=8):
        bx0, bx1, by0, by1 = box
        sx, sy = (w - 2 * pad) / (bx1 - bx0), (h - 2 * pad) / (by1 - by0)
        if iso: sx = sy = min(sx, sy)
        s.sx, s.sy = sx, sy
        s.cx, s.cy = x0 + w / 2 - (bx0 + bx1) / 2 * sx, y0 + h / 2 + (by0 + by1) / 2 * sy
    def X(s, x): return s.cx + x * s.sx
    def Y(s, y): return s.cy - y * s.sy
def box_of(X, m=0.06):
    lo, hi = X.min(0), X.max(0); d = hi - lo
    return [lo[0] - m * d[0], hi[0] + m * d[0], lo[1] - m * d[1], hi[1] + m * d[1]]
def pts(M, X, lab=None, r=3.2, gray_style='fill:var(--ink-2);opacity:.75'):
    if lab is None:
        return '<g style="' + gray_style + '">' + ''.join(f'<circle cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r}"/>' for p in X) + '</g>'
    out = ''
    for j in sorted(set(lab.tolist())):
        out += f'<g class="{PAL[j % len(PAL)]}">' + ''.join(f'<circle class="pd" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{r}"/>' for p in X[lab == j]) + '</g>'
    return out
def dots(M, X, lab, r=1.7):
    """compact dots: one path per cluster, zero-length segments with round caps"""
    out = ''
    for j in sorted(set(lab.tolist())):
        d = ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in X[lab == j])
        out += f'<g class="{PAL[j % len(PAL)]}"><path class="ps" d="{d}" style="stroke-width:{2*r};stroke-linecap:round;fill:none"/></g>'
    return out
def cross(x, y, s=7, cls='', w=3.2):
    return (f'<g class="{cls}"><path d="M{f(x-s)},{f(y-s)} L{f(x+s)},{f(y+s)} M{f(x+s)},{f(y-s)} L{f(x-s)},{f(y+s)}" style="stroke:var(--surface);stroke-width:{w+3};stroke-linecap:round"/>'
            f'<path class="ps" d="M{f(x-s)},{f(y-s)} L{f(x+s)},{f(y+s)} M{f(x+s)},{f(y-s)} L{f(x-s)},{f(y+s)}" style="stroke-width:{w};stroke-linecap:round"/></g>')
def cents(M, C, s=7):
    return ''.join(cross(M.X(c[0]), M.Y(c[1]), s, PAL[j % len(PAL)]) for j, c in enumerate(C))
def spokes(M, X, lab, C, op=.55):
    out = ''
    for j in sorted(set(lab.tolist())):
        out += f'<g class="{PAL[j % len(PAL)]}" style="opacity:{op}">' + ''.join(
            f'<line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(C[j][0]))}" y2="{f(M.Y(C[j][1]))}" style="stroke-width:1"/>' for p in X[lab == j]) + '</g>'
    return out
def frame(x, y, w, h): return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="8" style="fill:none;stroke:var(--line);stroke-width:1.2"/>'
def svg(vb, label, body, cls='fig big'):
    return f'<svg class="{cls}" viewBox="0 0 {vb[0]} {vb[1]}" role="img" aria-label="{label}">{body}</svg>'
def blobs(rng, specs):
    X, y = [], []
    for j, (cx, cy, s, n) in enumerate(specs):
        X.append(rng.normal([cx, cy], s, size=(n, 2))); y += [j] * n
    return np.vstack(X), np.array(y)

# ================================================================== 1. chapter opener: four jobs without labels
def opener():
    rng = np.random.default_rng(3)
    W, H = 640, 330
    cards = [('p-blue', 'Clustering', 'Sections 5.1 to 5.4', 'kmeans', 'k-means'),
             ('p-gold', 'Association rules', 'Section 5.5', 'basket', 'Apriori'),
             ('p-teal', 'Dimensionality reduction', 'Sections 5.6 and 5.7', 'pca', 'PCA'),
             ('p-rose', 'Anomaly detection', 'Section 5.8', 'anom', 'isolation forest')]
    q = ['Which items belong together?', 'What is bought together?', 'Which few numbers describe each row?', 'Which rows do not fit?']
    body = ''
    cw, ch = 310, 155
    for i, (col, title, secs, ic, rem) in enumerate(cards):
        x0, y0 = 6 + (i % 2) * (cw + 8), 6 + (i // 2) * (ch + 12)
        g = f'<g class="{col}"><rect class="pf" x="{x0}" y="{y0}" width="{cw}" height="{ch}" rx="12" style="stroke-width:1.8"/>'
        g += licon(ic, x0 + 12, y0 + 11, 24)
        g += text(x0 + 44, y0 + 29, title, 'pt h')
        g += text(x0 + 14, y0 + 54, q[i], 'sm') + text(x0 + 14, y0 + 74, secs, 'sm pt')
        # a small picture on the right half, a "remember" chip at the bottom left
        px, py, pw, ph = x0 + 170, y0 + 64, 128, 80
        if i == 0:
            X, lab = blobs(rng, [(0, 0, .35, 9), (2, .6, .35, 9), (.9, 1.9, .35, 9)])
            M = Map(box_of(X, .1), px, py, pw, ph)
            g += '</g>' + pts(M, X, lab, 3) + f'<g class="{col}">'
        elif i == 1:
            rows = [['bread', 'milk', 'eggs'], ['chips', 'salsa'], ['bread', 'milk'], ['chips', 'salsa', 'milk']]
            for r, row in enumerate(rows):
                xx = px
                for it in row:
                    hot = it in ('chips', 'salsa')
                    wdt = 7 * len(it) + 10
                    g += f'<rect x="{f(xx)}" y="{f(py + 2 + r * 19)}" width="{wdt}" height="15" rx="7" class="{"pd" if hot else "pf"}" style="stroke-width:1"/>'
                    g += f'<text x="{f(xx + wdt / 2)}" y="{f(py + 13.5 + r * 19)}" text-anchor="middle" style="font-size:10.5px;{"fill:var(--surface);" if hot else ""}font-weight:600">{it}</text>'
                    xx += wdt + 4
        elif i == 2:
            t = rng.normal(size=40); X = np.c_[t, .45 * t + .28 * rng.normal(size=40)]
            M = Map(box_of(X, .1), px, py, pw, ph)
            g += pts(M, X, r=2.6) + arrow(M.X(-2.2), M.Y(-.99), M.X(2.3), M.Y(1.03), 'ps', 2.4)
        else:
            X = rng.normal(size=(34, 2)) * .5
            M = Map([-1.6, 3.3, -1.5, 1.6], px, py, pw, ph)
            g += pts(M, X, r=2.6) + f'<circle class="pd" cx="{f(M.X(2.6))}" cy="{f(M.Y(1.0))}" r="4.5"/><circle class="ps" cx="{f(M.X(2.6))}" cy="{f(M.Y(1.0))}" r="10" style="fill:none;stroke-width:1.6"/>'
        g += text(x0 + 14, y0 + ch - 36, 'Remember one method:', 'sm')
        g += f'<rect class="pd" x="{x0 + 14}" y="{y0 + ch - 28}" width="{8 * len(rem) + 22}" height="20" rx="10"/>'
        g += f'<text x="{x0 + 25}" y="{y0 + ch - 13.5}" style="fill:var(--surface);font-weight:700;font-size:12.5px">{rem}</text></g>'
        body += f'<g class="f">{g}</g>'
    OUT['opener'] = svg((W, H), 'Four jobs that unsupervised learning does without labels. Clustering, Sections 5.1 to 5.4: which items belong together? Remember k-means. Association rules, Section 5.5: what is bought together? Remember Apriori. Dimensionality reduction, Sections 5.6 and 5.7: which few numbers describe each row? Remember PCA. Anomaly detection, Section 5.8: which rows do not fit? Remember isolation forest.', body, 'fig big xl')

# ================================================================== 2. what clustering does: customers before and after
def segment():
    rng = np.random.default_rng(11)
    X = np.vstack([rng.normal([cx, cy], [sx, sy], size=(30, 2)) for cx, cy, sx, sy in
                   [(2.2, 14, .6, 3.0), (2.8, 44, .8, 5.0), (8.6, 17, 1.0, 3.5), (9.2, 46, 1.1, 5.0)]])
    X[:, 0] = np.clip(X[:, 0], .3, 11.7); X[:, 1] = np.clip(X[:, 1], 6, 60)
    Z = (X - X.mean(0)) / X.std(0)
    best = None
    for s in range(20):
        lab, C, _ = lloyd(Z, kpp(Z, 4, np.random.default_rng(s)))
        J = wcss(Z, lab, C)
        if best is None or J < best[0]: best = (J, lab)
    lab = best[1]
    order = np.argsort([X[lab == j][:, 0].mean() * 100 + X[lab == j][:, 1].mean() for j in range(4)])
    lab = np.argsort(order)[lab]
    C = np.array([X[lab == j].mean(0) for j in range(4)])
    box = [0, 12, 0, 62]
    W, H = 640, 270
    def panel(x0, colored):
        M = Map(box, x0 + 34, 26, 250, 204, iso=False, pad=6)
        b = f'<line class="axis" x1="{x0+34}" y1="230" x2="{x0+284}" y2="230"/><line class="axis" x1="{x0+34}" y1="230" x2="{x0+34}" y2="26"/>'
        b += text(x0 + 159, 252, 'visits per month', 'sm', 'middle') + f'<text class="sm" transform="translate({x0+22},122) rotate(-90)" text-anchor="middle">spend per visit ($)</text>'
        if colored: b += spokes(M, X, lab, C, .45) + pts(M, X, lab, 3.4) + cents(M, C, 7)
        else: b += pts(M, X, None, 3.4)
        return b
    body = panel(0, False) + text(160, 16, 'Before: 120 customers, no labels', 'h', 'middle')
    body += f'<g class="f"><g class="p-slate">{arrow(300, 120, 340, 120, "ps", 2.4)}</g>{text(320, 108, "k = 4", "sm", "middle")}'
    body += panel(340, True) + text(500, 16, 'After k-means: four segments', 'h', 'middle') + '</g>'
    sizes = [int((lab == j).sum()) for j in range(4)]
    NUM['segment'] = dict(sizes=sizes, centroids=np.round(C, 1).tolist())
    OUT['segment'] = svg((W, H), 'Left: 120 customers plotted by visits per month and spend per visit, all in one gray. Right: the same customers colored by the four clusters k-means finds, each joined by thin lines to its centroid, drawn as a cross: few visits with small spend, few visits with large spend, many visits with small spend, many visits with large spend.', body)

# ================================================================== 3. the objective: spokes, at the mean and off it
def objective():
    rng = np.random.default_rng(5)
    X, y = blobs(rng, [(0, 0, .55, 9), (3.2, 1.2, .6, 9)])
    C = np.array([X[y == j].mean(0) for j in range(2)])
    J0 = wcss(X, y, C)
    Cs = C + np.array([[.7, .5], [-.6, -.6]])
    J1 = wcss(X, y, Cs)
    box = box_of(np.vstack([X, Cs]), .12)
    W, H = 640, 230
    body = ''
    for i, (CC, J, ttl) in enumerate([(C, J0, 'Each centroid at the mean of its points'), (Cs, J1, 'Same groups, centroids moved off the mean')]):
        x0 = i * 325
        M = Map(box, x0 + 5, 26, 305, 170)
        g = frame(x0 + 4, 26, 308, 172) + spokes(M, X, y, CC, .8) + pts(M, X, y, 3.6) + cents(M, CC, 7)
        g += text(x0 + 158, 16, ttl, 'h', 'middle')
        g += f'<text x="{x0 + 158}" y="222" text-anchor="middle" class="{"pt" if i else ""}" style="font-weight:700">WCSS = sum of squared line lengths = {J:.2f}</text>'
        body += g if i == 0 else f'<g class="f p-rose">{g}</g>'
    NUM['objective'] = dict(J_mean=round(J0, 2), J_shift=round(J1, 2))
    OUT['objective'] = svg((W, H), f'Two groups of nine points, each point joined by a line to its group centroid. Left: centroids at the group means, sum of squared line lengths {J0:.2f}. Right: the same groups with the centroids moved away from the means, sum {J1:.2f}.', body)

# ================================================================== 4. the loop: initialize, assign, update, repeat
def loop():
    rng = np.random.default_rng(8)
    X, _ = blobs(rng, [(0, 0, .5, 10), (3, .3, .5, 10), (1.5, 2.6, .5, 10)])
    C0 = np.array([[.2, 2.0], [1.0, .6], [3.4, 2.4]])
    D = ((X[:, None] - C0[None]) ** 2).sum(-1); lab = D.argmin(1)
    C1 = np.array([X[lab == j].mean(0) for j in range(3)])
    labF, CF, hist = lloyd(X, C0)
    box = box_of(X, .12)
    W, H = 640, 250
    titles = [('1  Initialize', 'pick k starting centroids'), ('2  Assign', 'each point to its nearest centroid'), ('3  Update', 'move each centroid to the mean')]
    body = ''
    for i in range(3):
        x0 = 4 + i * 214
        M = Map(box, x0, 44, 202, 150)
        g = frame(x0, 44, 202, 152) + text(x0 + 4, 16, titles[i][0], 'h') + text(x0 + 4, 34, titles[i][1], 'sm')
        if i == 0: g += pts(M, X, None, 3.4) + cents(M, C0, 7)
        elif i == 1: g += spokes(M, X, lab, C0, .45) + pts(M, X, lab, 3.4) + cents(M, C0, 7)
        else:
            g += pts(M, X, lab, 3.4)
            for j in range(3):
                g += f'<g class="{PAL[j]}" style="opacity:.55"><circle class="ps" cx="{f(M.X(C0[j][0]))}" cy="{f(M.Y(C0[j][1]))}" r="6" style="fill:none;stroke-dasharray:2 2;stroke-width:1.5"/></g>'
                g += f'<g class="{PAL[j]}">' + arrow(M.X(C0[j][0]), M.Y(C0[j][1]), M.X(C1[j][0]), M.Y(C1[j][1]), 'ps', 1.8, 7) + '</g>'
            g += cents(M, C1, 7)
        if i: g = f'<g class="f">{g}</g>'
        body += g
    body += f'<g class="f"><g class="p-slate"><path class="ps" d="M 535 204 C 535 240, 320 244, 320 206" style="fill:none;stroke-width:2.2"/><path class="pd" d="M320,200 l-5,9 h10 z"/></g>'
    body += text(428, 244, f'repeat 2 and 3 until no point changes cluster ({len(hist) - 1} updates here)', 'sm', 'middle') + '</g>'
    NUM['loop'] = dict(updates=len(hist) - 1)
    OUT['loop'] = svg((W, H), f'Three panels on the same thirty points. 1 Initialize: three centroids are placed, the points are gray. 2 Assign: each point takes the color of its nearest centroid. 3 Update: each centroid moves along an arrow to the mean of its points. A curved arrow from panel 3 back to panel 2 says: repeat 2 and 3 until no point changes cluster; here that takes {len(hist) - 1} updates.', body, 'fig big xl')

# ================================================================== 5. worked example (the deck's six points)
def example():
    P = np.array([[1, 1], [1, 2], [2, 1], [8, 8], [9, 8], [8, 9]], float); names = 'ABCDEF'
    C0 = np.array([[1, 1], [9, 8]], float)
    D = np.sqrt(((P[:, None] - C0[None]) ** 2).sum(-1)); lab = D.argmin(1)
    C1 = np.array([P[lab == j].mean(0) for j in range(2)])
    D1 = np.sqrt(((P[:, None] - C1[None]) ** 2).sum(-1)); lab1 = D1.argmin(1)
    J0 = float((D[np.arange(6), lab] ** 2).sum()); J1 = float((D1[np.arange(6), lab1] ** 2).sum())
    NUM['example'] = dict(d0=np.round(D, 2).tolist(), lab=lab.tolist(), C1=C1.tolist(), d1=np.round(D1, 2).tolist(), lab1=lab1.tolist(), J0=J0, J1=round(J1, 4))
    W, H = 640, 250
    M = Map([0, 10, 0, 10], 30, 8, 230, 230, pad=4)
    g = ''
    for v in range(0, 11, 2):
        g += f'<line x1="{f(M.X(v))}" y1="{f(M.Y(0))}" x2="{f(M.X(v))}" y2="{f(M.Y(10))}" style="stroke:var(--line);stroke-width:.8"/><line x1="{f(M.X(0))}" y1="{f(M.Y(v))}" x2="{f(M.X(10))}" y2="{f(M.Y(v))}" style="stroke:var(--line);stroke-width:.8"/>'
        g += text(M.X(v), M.Y(0) + 13, str(v), 'sm', 'middle') + text(M.X(0) - 5, M.Y(v) + 4, str(v), 'sm', 'end')
    g += pts(M, P, lab, 4.2)
    off = {'A': (-12, 14), 'B': (-12, -4), 'C': (6, 14), 'D': (-14, 14), 'E': (6, 14), 'F': (-12, -4)}
    for nm, p in zip(names, P): g += text(M.X(p[0]) + off[nm][0], M.Y(p[1]) + off[nm][1], nm, 'sm')
    g += '<g class="f">' + ''.join(f'<g class="{PAL[j]}" style="opacity:.6"><circle class="ps" cx="{f(M.X(C0[j][0]))}" cy="{f(M.Y(C0[j][1]))}" r="9" style="fill:none;stroke-dasharray:2 2;stroke-width:1.6"/></g>' for j in range(2)) + cents(M, C1, 6) + '</g>'
    # right: the two steps as compact text
    r = f'<g class="f">{text(300, 30, "Start:", "h")}' + tex(360, 30, r'\(\mu_1 = (1, 1),\ \ \mu_2 = (9, 8)\)', 'ink') + '</g>'
    r += f'<g class="f">{text(300, 78, "Assign:", "h")}' + tex(372, 78, r'\(C_1 = \{A, B, C\},\ \ C_2 = \{D, E, F\}\)', 'ink') + '</g>'
    r += f'<g class="f">{text(300, 126, "Update:", "h")}' + tex(376, 126, r'\(\mu_1 = (\tfrac{4}{3}, \tfrac{4}{3}),\ \ \mu_2 = (\tfrac{25}{3}, \tfrac{25}{3})\)', 'ink') + '</g>'
    r += f'<g class="f">{text(300, 174, "Assign again:", "h")}{text(420, 174, "no point changes: converged")}'
    r += text(300, 210, f'WCSS: {J0:.0f} at the start, {J1:.3f} at the end', 'sm') + '</g>'
    OUT['example'] = svg((W, H), 'Six points on a grid: A (1, 1), B (1, 2), C (2, 1) in the lower left and D (8, 8), E (9, 8), F (8, 9) in the upper right. Starting centroids (1, 1) and (9, 8). After one assignment and one update the centroids sit at (4/3, 4/3) and (25/3, 25/3), and a second assignment changes nothing.', g + r)

# ================================================================== 6. initialization: a bad local minimum vs k-means++
def init():
    rng = np.random.default_rng(21)
    X, y = blobs(rng, [(-2.2, 1.4, .55, 40), (2.0, 1.6, .55, 40), (-1.6, -1.7, .55, 40), (2.3, -1.4, .55, 40)])
    res = []
    for s in range(400):
        r = np.random.default_rng(1000 + s)
        lab, C, _ = lloyd(X, rand_init(X, 4, r)); res.append(('rand', s, wcss(X, lab, C), lab, C))
        lab, C, _ = lloyd(X, kpp(X, 4, r)); res.append(('pp', s, wcss(X, lab, C), lab, C))
    best = min(r[2] for r in res)
    bad = lambda r: r[2] > 1.05 * best
    pr = [r for r in res if r[0] == 'rand']; pp = [r for r in res if r[0] == 'pp']
    frac_r, frac_p = sum(map(bad, pr)) / len(pr), sum(map(bad, pp)) / len(pp)
    worst_typical = sorted([r for r in pr if bad(r)], key=lambda r: r[2])[len([r for r in pr if bad(r)]) // 2]
    good = min(pp, key=lambda r: r[2])
    NUM['init'] = dict(best=round(best, 1), bad=round(worst_typical[2], 1), frac_random_bad=frac_r, frac_pp_bad=frac_p, runs=len(pr))
    box = box_of(X, .08)
    W, H = 640, 250
    body = ''
    for i, (r, ttl, cls) in enumerate([(worst_typical, 'Stuck: a poor local minimum', 'p-rose'), (good, 'The good solution', 'p-green')]):
        x0 = i * 325
        M = Map(box, x0 + 5, 24, 305, 190)
        g = frame(x0 + 4, 24, 308, 192) + pts(M, X, r[3], 3) + cents(M, r[4], 7)
        g += text(x0 + 158, 15, ttl, 'h', 'middle') + f'<g class="{cls}">{text(x0 + 158, 240, f"WCSS = {r[2]:.1f}", "pt h", "middle")}</g>'
        body += g if i == 0 else f'<g class="f">{g}</g>'
    OUT['init'] = svg((W, H), f'The same four groups of 40 points clustered twice with k = 4. Left, from an unlucky random start: two centroids share one group and one centroid covers two groups; WCSS {worst_typical[2]:.1f}. Right: one centroid per group; WCSS {good[2]:.1f}.', body)

# ================================================================== 7. scaling: raw units vs standardized
def scaling():
    rng = np.random.default_rng(4)
    n = 60
    age = np.r_[rng.normal(25, 3, n), rng.normal(55, 4, n)]
    inc = rng.normal(60000, 15000, 2 * n)
    y = np.r_[np.zeros(n, int), np.ones(n, int)]
    X = np.c_[age, inc]
    def best_km(Z, k=2):
        b = None
        for s in range(10):
            lab, C, _ = lloyd(Z, kpp(Z, k, np.random.default_rng(s)))
            J = wcss(Z, lab, C)
            if b is None or J < b[0]: b = (J, lab)
        return b[1]
    lab_raw = best_km(X)
    Z = (X - X.mean(0)) / X.std(0)
    lab_std = best_km(Z)
    agree = lambda l: max(np.mean(l == y), np.mean(l != y))
    NUM['scaling'] = dict(raw=agree(lab_raw), std=agree(lab_std), age_sd=X[:, 0].std(), inc_sd=X[:, 1].std())
    # draw both on the same (age, income in $1000) axes, not isotropic
    W, H = 640, 260
    box = [15, 70, 15, 105]
    body = ''
    for i, (lab, ttl, sub) in enumerate([(lab_raw, 'k-means on the raw numbers', f'splits by income only: {agree(lab_raw):.0%} match the age groups'),
                                         (lab_std, 'k-means after standardizing', f'finds the two age groups: {agree(lab_std):.0%} match')]):
        x0 = i * 325
        M = Map(box, x0 + 40, 26, 270, 180, iso=False, pad=4)
        P = np.c_[X[:, 0], X[:, 1] / 1000]
        g = f'<line class="axis" x1="{x0+40}" y1="206" x2="{x0+310}" y2="206"/><line class="axis" x1="{x0+40}" y1="206" x2="{x0+40}" y2="26"/>'
        for a in (20, 40, 60): g += text(M.X(a), 219, str(a), 'sm', 'middle')
        for v in (25, 60, 95): g += text(x0 + 36, M.Y(v) + 4, str(v), 'sm', 'end')
        g += text(x0 + 175, 234, 'age (years)', 'sm', 'middle') + f'<text class="sm" transform="translate({x0+12},116) rotate(-90)" text-anchor="middle">income ($1000)</text>'
        g += pts(M, P, lab, 3) + text(x0 + 175, 16, ttl, 'h', 'middle') + text(x0 + 175, 252, sub, 'sm', 'middle')
        body += g if i == 0 else f'<g class="f">{g}</g>'
    OUT['scaling'] = svg((W, H), f'120 people, age against income. Two age groups are plain to see. Left: k-means on the raw numbers, where income differences of thousands of dollars swamp age differences of years, cuts the data into high and low income; only {agree(lab_raw):.0%} of points match the age groups. Right: after standardizing both features, k-means finds the two age groups; {agree(lab_std):.0%} match.', body)

# ================================================================== 8. methods side by side (previews 5.2 to 5.4)
def zoo():
    from sklearn import datasets, cluster, mixture
    from sklearn.preprocessing import StandardScaler
    n = 180
    sets = []
    X, _ = datasets.make_blobs(n_samples=n, cluster_std=[1.0, 2.5, 0.5], random_state=170); sets.append(('Uneven spread', X, 3, .18))
    X, _ = datasets.make_blobs(n_samples=n, random_state=170); X = X @ np.array([[0.6, -0.6], [-0.4, 0.8]]); sets.append(('Stretched', X, 3, .15))
    X, _ = datasets.make_moons(n_samples=n, noise=.06, random_state=1); sets.append(('Moons', X, 2, .3))
    X, _ = datasets.make_circles(n_samples=n, factor=.45, noise=.05, random_state=1); sets.append(('Rings', X, 2, .3))
    meth = [('k-means', '5.1'), ('Single linkage', '5.2'), ('DBSCAN', '5.3'), ('Gaussian mixture', '5.4')]
    W = 640; cw, chh, top, left = 146, 96, 40, 56
    H = top + 4 * (chh + 6) + 4
    body = ''
    for c, (nm, sec) in enumerate(meth):
        x = left + c * (cw + 4)
        if c == 0: body += f'<g class="p-blue"><rect class="pf" x="{x-2}" y="2" width="{cw+4}" height="{H-4}" rx="10" style="stroke-width:1.6"/></g>'
        body += text(x + cw / 2, 18, nm, 'h', 'middle') + text(x + cw / 2, 33, 'Section ' + sec, 'sm', 'middle')
    for r, (nm, X, k, eps) in enumerate(sets):
        X = StandardScaler().fit_transform(X)
        y0 = top + r * (chh + 6)
        body += f'<text class="sm" transform="translate({left - 10},{y0 + chh / 2}) rotate(-90)" text-anchor="middle" style="font-weight:700">{nm}</text>'
        labs = [cluster.KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X),
                cluster.AgglomerativeClustering(n_clusters=k, linkage='single').fit_predict(X),
                cluster.DBSCAN(eps=eps, min_samples=5).fit_predict(X),
                mixture.GaussianMixture(n_components=k, covariance_type='full', random_state=0).fit(X).predict(X)]
        box = box_of(X, .05)
        cell = ''
        for c, lab in enumerate(labs):
            x = left + c * (cw + 4)
            M = Map(box, x, y0, cw, chh, pad=5)
            cell += frame(x, y0, cw, chh)
            noise = lab < 0
            if noise.any(): cell += '<path d="' + ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in X[noise]) + '" style="stroke:var(--ink);stroke-width:3;stroke-linecap:round;fill:none"/>'
            # order clusters by size so colors are stable
            ids = [j for j in sorted(set(lab[~noise].tolist()), key=lambda j: -(lab == j).sum())]
            rel = np.full(len(lab), -1);
            for t, j in enumerate(ids): rel[lab == j] = t
            cell += dots(M, X[~noise], rel[~noise], 1.7)
        body += f'<g class="f">{cell}</g>'
    OUT['zoo'] = svg((W, H), 'A grid of small scatter plots. Columns: k-means, single-linkage hierarchical clustering, DBSCAN and a Gaussian mixture. Rows: three blobs of uneven spread, three stretched blobs, two moons and two rings. k-means cuts the moons and the rings with straight lines and splits the stretched blobs wrongly; single linkage and DBSCAN follow the moons and rings; the Gaussian mixture handles the stretched blobs. DBSCAN marks some points as noise, drawn in black.', body, 'fig big xl')

# ================================================================== 9. silhouette of one point
def silhouette():
    rng = np.random.default_rng(9)
    X, y = blobs(rng, [(0, 0, .5, 8), (3, .2, .5, 8), (1.4, 2.6, .5, 8)])
    i = int(np.argmin(((X[y == 0] - [0.6, 0.35]) ** 2).sum(1)))
    i = np.where(y == 0)[0][i]
    a = np.mean([np.linalg.norm(X[i] - X[t]) for t in np.where(y == 0)[0] if t != i])
    bs = [np.mean([np.linalg.norm(X[i] - X[t]) for t in np.where(y == j)[0]]) for j in (1, 2)]
    jb = 1 + int(np.argmin(bs)); b = min(bs); s = (b - a) / max(a, b)
    NUM['silhouette'] = dict(a=round(a, 2), b=round(b, 2), s=round(s, 2), other=round(max(bs), 2))
    W, H = 640, 230
    M = Map(box_of(X, .1), 4, 6, 330, 218)
    g = ''
    g += '<g class="p-blue" style="opacity:.7">' + ''.join(f'<line class="ps" x1="{f(M.X(X[i][0]))}" y1="{f(M.Y(X[i][1]))}" x2="{f(M.X(X[t][0]))}" y2="{f(M.Y(X[t][1]))}" style="stroke-width:1.2"/>' for t in np.where(y == 0)[0] if t != i) + '</g>'
    g += f'<g class="f"><g class="{PAL[jb]}" style="opacity:.7">' + ''.join(f'<line class="ps" x1="{f(M.X(X[i][0]))}" y1="{f(M.Y(X[i][1]))}" x2="{f(M.X(X[t][0]))}" y2="{f(M.Y(X[t][1]))}" style="stroke-width:1.2;stroke-dasharray:4 3"/>' for t in np.where(y == jb)[0]) + '</g></g>'
    g += pts(M, X, y, 3.6) + f'<circle cx="{f(M.X(X[i][0]))}" cy="{f(M.Y(X[i][1]))}" r="7" style="fill:none;stroke:var(--ink);stroke-width:2"/>'
    r = '<g class="p-blue">' + text(352, 30, f'a = {a:.2f}', 'pt h') + text(352, 48, 'mean distance to its own cluster', 'sm') + '</g>'
    r += f'<g class="f"><g class="{PAL[jb]}">' + text(352, 80, f'b = {b:.2f}', 'pt h') + text(352, 98, 'mean distance to the nearest other cluster', 'sm') + '</g></g>'
    r += '<g class="f">' + tex(352, 136, rf'\( s = \dfrac{{b - a}}{{\max(a, b)}} = {s:.2f} \)', 'ink', fs=18) + text(352, 186, 'near +1: well inside its cluster', 'sm') + text(352, 204, 'near 0: on a border', 'sm') + text(352, 222, 'below 0: probably in the wrong cluster', 'sm') + '</g>'
    OUT['silhouette'] = svg((W, H), f'Three clusters of eight points. One circled point of the blue cluster is joined by solid lines to the other blue points, mean distance a = {a:.2f}, and by dashed lines to the points of the nearest other cluster, mean distance b = {b:.2f}. Its silhouette is (b minus a) over the larger of the two, {s:.2f}.', g + r)


# ================================================================== 10. k-means++: the D(x)^2 rule on the four groups
def kppfig():
    rng = np.random.default_rng(21)
    X, y = blobs(rng, [(-2.2, 1.4, .55, 40), (2.0, 1.6, .55, 40), (-1.6, -1.7, .55, 40), (2.3, -1.4, .55, 40)])
    i0 = int(np.argmin(((X - [-2.0, 1.2]) ** 2).sum(1)))          # the first centroid: a point of the top-left group
    D2 = ((X - X[i0]) ** 2).sum(1); p = D2 / D2.sum()
    own = float(p[y == y[i0]].sum())
    # full k-means++ run from this first centroid, seeded
    r = np.random.default_rng(5); C = [X[i0]]
    while len(C) < 4:
        d = ((X[:, None] - np.array(C)[None]) ** 2).sum(-1).min(1); C.append(X[r.choice(len(X), p=d / d.sum())])
    C = np.array(C); groups = sorted(set(int(y[int(np.argmin(((X - c) ** 2).sum(1)))]) for c in C))
    NUM['kpp'] = dict(own=own, groups_hit=len(groups))
    box = box_of(X, .1)
    W, H = 640, 236
    titles = [('1  First centroid at random', 'every point equally likely'), ('2  Next: far points likely', 'dot area = chance of being picked'), ('3  After four picks', 'one centroid per group')]
    body = ''
    for k in range(3):
        x0 = 4 + k * 214
        M = Map(box, x0, 44, 202, 168)
        g = frame(x0, 44, 202, 170) + text(x0 + 4, 16, titles[k][0], 'h') + text(x0 + 4, 34, titles[k][1], 'sm')
        if k == 0: g += pts(M, X, None, 3) + cross(M.X(X[i0][0]), M.Y(X[i0][1]), 7, 'p-blue')
        elif k == 1:
            rad = 1.0 + 70 * np.sqrt(p)
            g += '<g class="p-orange">' + ''.join(f'<circle class="pf" cx="{f(M.X(q[0]))}" cy="{f(M.Y(q[1]))}" r="{f(rr)}" style="stroke-width:.8"/>' for q, rr in zip(X, rad)) + '</g>'
            g += cross(M.X(X[i0][0]), M.Y(X[i0][1]), 7, 'p-blue')
            g += f'<g class="p-blue">{text(x0 + 8, 206, f"own group: {own:.1%} of the chance", "sm pt")}</g>'
        else: g += pts(M, X, None, 3) + cents(M, C, 7)
        body += g if k == 0 else f'<g class="f">{g}</g>'
    OUT['kpp'] = svg((W, H), f'Three panels on the four groups of 40 points. 1: the first centroid is a random point of the top-left group. 2: every other point is drawn with area proportional to its chance of becoming the second centroid, the squared distance to the first one; the points of the top-left group together have only {own:.1%} of the chance. 3: after four picks there is one centroid in each group.', body, 'fig big')

# ================================================================== 11. Voronoi cells: straight borders
def clip(poly, a, b):
    """keep the part of a convex polygon where a . x <= b"""
    out = []
    for i in range(len(poly)):
        P, Q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = a @ P - b, a @ Q - b
        if fp <= 0: out.append(P)
        if fp * fq < 0: out.append(P + (Q - P) * fp / (fp - fq))
    return out
def voronoi():
    rng = np.random.default_rng(12)
    C = np.array([[-1.6, .9], [1.7, 1.3], [.2, -1.5]])
    X = rng.uniform([-3.4, -2.8], [3.4, 2.8], size=(70, 2))
    lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    box = [-3.5, 3.5, -2.9, 2.9]
    W, H = 640, 250
    M = Map(box, 6, 6, 330, 238, pad=2)
    g = ''
    for j in range(3):
        poly = [np.array(v, float) for v in [(box[0], box[2]), (box[1], box[2]), (box[1], box[3]), (box[0], box[3])]]
        for t in range(3):
            if t == j: continue
            a = 2 * (C[t] - C[j]); b = (C[t] @ C[t]) - (C[j] @ C[j])
            poly = clip(poly, a, b)
        g += f'<g class="{PAL[j]}"><path class="pf" d="M' + ' L'.join(f'{f(M.X(v[0]))},{f(M.Y(v[1]))}' for v in poly) + ' z" style="stroke-width:1.4;opacity:.9"/></g>'
    g += pts(M, X, lab, 3) + cents(M, C, 7)
    # the bisector between centroids 0 and 1, highlighted
    m = (C[0] + C[1]) / 2; dvec = C[1] - C[0]; nvec = np.array([-dvec[1], dvec[0]]) / np.linalg.norm(dvec)
    g += f'<g class="f"><line x1="{f(M.X(C[0][0]))}" y1="{f(M.Y(C[0][1]))}" x2="{f(M.X(C[1][0]))}" y2="{f(M.Y(C[1][1]))}" style="stroke:var(--ink);stroke-width:1.4;stroke-dasharray:4 3"/>'
    g += f'<circle cx="{f(M.X(m[0]))}" cy="{f(M.Y(m[1]))}" r="3.5" style="fill:var(--ink)"/></g>'
    r = '<g class="f">' + text(356, 50, 'Each region holds the points', 'h') + text(356, 70, 'closest to one centroid: a Voronoi cell.', 'h') + '</g>'
    r += '<g class="f">' + text(356, 112, 'The border between two cells is the', '') + text(356, 132, 'perpendicular bisector of their centroids', '') + text(356, 152, '(dashed line, midpoint marked).', '') + '</g>'
    r += '<g class="f">' + text(356, 194, 'So k-means can only cut space', 'pt h', extra=' style="fill:var(--maroon-ink)"') + text(356, 214, 'with straight walls.', 'pt h', extra=' style="fill:var(--maroon-ink)"') + '</g>'
    OUT['voronoi'] = svg((W, H), 'Three centroids divide the plane into three shaded regions with straight borders. Every point takes the color of the region it falls in. A dashed segment joins two centroids; the border between their regions passes through its midpoint at a right angle. Text: each region holds the points closest to one centroid, a Voronoi cell; the border between two cells is the perpendicular bisector of their centroids; so k-means can only cut space with straight walls.', g + r)

if __name__ == '__main__':   # fig52.py imports the helpers above
    for fn in (opener, segment, objective, loop, example, init, scaling, zoo, silhouette, kppfig, voronoi): fn()
    OUT['_num'] = json.loads(json.dumps(NUM, default=float))
    json.dump(OUT, open(os.path.join(HERE, 'fig51.json'), 'w'), indent=0)
    for k, v in NUM.items(): print(k, v)
    print({k: len(v) for k, v in OUT.items()})
