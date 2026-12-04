"""Section 4.7 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 88-106
(k-nearest neighbors), recreated with the section's own data:
  idea     the query with its k = 3 and k = 7 neighborhoods, where the vote flips (slide 88)
  walk     points for the c4knnwalk animation: distances, sort, take k, vote (slides 89, 93, 99)
  lazy     eager versus lazy learning: work and memory, counted (slides 97, 98)
  dist     Euclidean, Manhattan, Chebyshev; the unit "circles"; cosine and Hamming (slides 100, 101)
  kreg     decision regions on the two-moons data of the Python cell at k = 1, 15, 151 (slides 104, 105)
  cvk      training, cross-validation and test error against k, complexity growing to the right (slide 104)
  scale    the motor example in raw units and in standard units (slide 95)
  weight   plain and distance-weighted votes for the same three neighbors (slide 102)
  regr     k-NN regression: a staircase (slide 103)
  curse    nearest / farthest distance and the 1% neighborhood against the number of features (slide 105)
Every number is computed here. The moons data are exactly those of the section's Python cell (course.py).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig47.py
Writes fig47.json and prints the numbers quoted in the section text."""
import json, math, os, sys
import numpy as np
from svgkit import f, arrow, text, tex as M
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'site', 'py'))
from course import moons, train_test_split, accuracy, standardize
out, nums = {}, {}
CA, CB = 'p-rose', 'p-blue'                  # class A / class B (class 0 / 1), as in 4.3 and 4.4
TR, VA, TE = 'p-teal', 'p-gold', 'p-rose'    # training, validation, test (as in 4.5 and 4.6)
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'

def path(pts): return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
def curve(pts, col, w=2.4, dash=None, op=1):
    ds = f';stroke-dasharray:{dash}' if dash else ''
    return f'<g class="{col}"><path class="ps" d="{path(pts)}" style="fill:none;stroke-width:{w}{ds};opacity:{op}"/></g>'
def dot(x, y, col, r=4, ring=False, op=1):
    st = 'stroke:var(--surface);stroke-width:1.4' if not ring else 'fill:none;stroke-width:2.2'
    return f'<g class="{col}"><circle class="{"ps" if ring else "pd"}" cx="{f(x)}" cy="{f(y)}" r="{r}" style="{st};opacity:{op}"/></g>'
def star(x, y, r=7):
    p = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5; rr = r if i % 2 == 0 else r * 0.45
        p.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    return f'<path class="pd" d="{path(p)}z" style="stroke:var(--surface);stroke-width:1"/>'
def tri(x, y, r=7): return f'<path class="pd" d="M{f(x)},{f(y - r)}L{f(x + r * 0.9)},{f(y + r * 0.6)}L{f(x - r * 0.9)},{f(y + r * 0.6)}z" style="stroke:var(--surface);stroke-width:1"/>'
def mark(x, y, c, r=7): return f'<g class="{CA if c == 0 else CB}">' + (star(x, y, r) if c == 0 else tri(x, y, r)) + '</g>'
def frame(x0, y0, w, h): return f'<rect x="{f(x0)}" y="{f(y0)}" width="{f(w)}" height="{f(h)}" rx="6" style="fill:none;stroke:var(--line)"/>'
def fo(x, y, w, h, content, fs=14, cls='ink', align='center'):
    return (f'<foreignObject x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"><div xmlns="http://www.w3.org/1999/xhtml" '
            f'class="fo {cls}" style="font-size:{fs}px;text-align:{align}">{content}</div></foreignObject>')
def qmark(x, y, s=9):
    return (f'<rect x="{f(x - s)}" y="{f(y - s)}" width="{2 * s}" height="{2 * s}" rx="3" style="fill:var(--p-gold);stroke:var(--surface);stroke-width:1.4"/>'
            + text(x, y + 5, '?', '', 'middle', ' style="font:700 14px var(--ui);fill:#1a1a1a"'))
def bigger(svg, fs):
    """Raise the size of every small label (class sm) of a figure to fs px."""
    import re as _re
    def one(m):
        tag = m.group(0)
        if 'font-size' in tag: return _re.sub(r'font-size:[\d.]+px', f'font-size:{fs}px', tag)
        if ' style="' in tag: return tag.replace(' style="', f' style="font-size:{fs}px;', 1)
        return tag[:-1] + f' style="font-size:{fs}px">'
    return _re.sub(r'<text class="[^"]*\bsm\b[^"]*"[^>]*>', one, svg)
def knn_vote(X, y, q, k, w=None):
    d = np.sqrt(((X - q) ** 2).sum(1)); o = np.argsort(d, kind='stable')[:k]
    return np.bincount(y[o], minlength=2), d, o

# =============== A. idea: the vote flips between k = 3 and k = 7 (slide 88) ===============
for seed in range(5000):
    R = np.random.default_rng(seed)
    XA = R.normal([-0.9, 0.55], 0.62, (9, 2)); XB = R.normal([0.95, -0.25], 0.62, (9, 2))
    X = np.r_[XA, XB]; Y = np.r_[np.zeros(9, int), np.ones(9, int)]; Q = np.array([0.0, 0.1])
    v3, d, o = knn_vote(X, Y, Q, 3); v7, _, _ = knn_vote(X, Y, Q, 7)
    ds = np.sort(d)
    if (v3[1] == 2 and v7[0] == 4 and ds[2] < ds[3] - 0.08 and ds[6] < ds[7] - 0.08 and ds[0] > 0.18
            and np.abs(X[:, 0] - Q[0]).max() < 2.7 and np.abs(X[:, 1] - Q[1]).max() < 1.7
            and np.min([np.linalg.norm(X[i] - X[j]) for i in range(18) for j in range(i)]) > 0.18):
        break
else: raise SystemExit('no seed for the idea figure')
nums['idea'] = dict(seed=seed, k3=v3.tolist(), k7=v7.tolist())
IX0, IY0, IS = 210, 130, 68                       # center pixel of the query, pixels per unit
ix = lambda v: IX0 + (v - Q[0]) * IS; iy = lambda v: IY0 - (v - Q[1]) * IS
r3 = (ds[2] + ds[3]) / 2 * IS; r7 = (ds[6] + ds[7]) / 2 * IS
g = [f'<svg class="fig big c4-h15" viewBox="0 0 640 262" role="img" aria-label="Eighteen training points of two classes, stars for class A and triangles for class B, around a new point marked with a question mark. The 3 nearest neighbors are {v3[1]} triangles and {v3[0]} star, so k = 3 answers B. The 7 nearest are {v7[0]} stars and {v7[1]} triangles, so k = 7 answers A.">']
g.append(f'<line class="axis" x1="20" y1="252" x2="420" y2="252"/><line class="axis" x1="20" y1="252" x2="20" y2="6"/>')
g.append(text(416, 246, 'feature 1', 'sm', 'end') + text(26, 16, 'feature 2', 'sm', 'start'))
g.append(f'<g class="f"><circle cx="{IX0}" cy="{IY0}" r="{f(r3)}" style="fill:var(--p-gold-soft);fill-opacity:.55;stroke:var(--p-gold);stroke-width:2;stroke-dasharray:6 4"/></g>')
g.append(f'<g class="f"><circle cx="{IX0}" cy="{IY0}" r="{f(r7)}" style="fill:none;stroke:var(--p-purple);stroke-width:2;stroke-dasharray:6 4"/></g>')
for (a, b), c in zip(X, Y): g.append(mark(ix(a), iy(b), c, 8))
g.append(qmark(IX0, IY0))
g.append(f'<g class="p-gold f"><text class="pt h" x="452" y="70" style="font-size:16px">k = 3</text>' + text(452, 92, f'{v3[1]} triangles, {v3[0]} star', 'sm', 'start') + text(452, 112, '→ class B', 'pt h', 'start', ' style="font-size:15px"') + '</g>')
g.append(f'<g class="p-purple f"><text class="pt h" x="452" y="160" style="font-size:16px">k = 7</text>' + text(452, 182, f'{v7[0]} stars, {v7[1]} triangles', 'sm', 'start') + text(452, 202, '→ class A', 'pt h', 'start', ' style="font-size:15px"') + '</g>')
g.append(mark(452, 18, 0, 7) + text(466, 23, 'class A', 'sm', 'start') + mark(532, 18, 1, 7) + text(546, 23, 'class B', 'sm', 'start'))
g.append('</svg>'); out['idea'] = ''.join(g)

# =============== B. points for the c4knnwalk animation (slides 89, 93, 99) ===============
for seed in range(5000):
    R = np.random.default_rng(100 + seed)
    WA = R.uniform([0.4, 0.4], [4.6, 5.6], (13, 2)); WB = R.uniform([4.4, 0.4], [9.6, 5.6], (13, 2))
    X = np.r_[WA, WB]; Y = np.r_[np.zeros(13, int), np.ones(13, int)]; Q = np.array([4.7, 3.4])
    v5, d, o = knn_vote(X, Y, Q, 5); ds = np.sort(d)
    if (v5[0] == 3 and ds[4] < ds[5] - 0.15 and ds[0] > 0.35
            and np.min([np.linalg.norm(X[i] - X[j]) for i in range(26) for j in range(i)]) > 0.38): break
else: raise SystemExit('no seed for the walk')
WALK = dict(q=[round(float(v), 2) for v in Q], pts=[[round(float(a), 2), round(float(b), 2), int(c)] for (a, b), c in zip(X, Y)])
Xw = np.array([p[:2] for p in WALK['pts']]); Yw = np.array([p[2] for p in WALK['pts']]); Qw = np.array(WALK['q'])
votes = {k: knn_vote(Xw, Yw, Qw, k)[0].tolist() for k in (1, 3, 5, 7, 9)}
nums['walk'] = dict(seed=100 + seed, n=26, votes=votes, d5=[round(float(v), 2) for v in np.sort(np.sqrt(((Xw - Qw) ** 2).sum(1)))[:6]])
out['walk_json'] = json.dumps(WALK, separators=(',', ':'))

# =============== C. eager versus lazy, counted (slides 97, 98) ===============
n_, d_, E_ = 10 ** 6, 100, 100
COST = [('Training work', 2 * E_ * n_ * d_, 2 * n_ * d_, '100 passes of gradient descent', 'one pass for μ and σ'),
        ('Numbers kept', d_ + 1, n_ * (d_ + 1), 'the weights', 'every example and label'),
        ('Work per prediction', d_, n_ * d_, 'one dot product', 'a distance to every example')]
nums['lazy'] = {c[0]: [c[1], c[2]] for c in COST}
def sci(v):
    e = int(math.floor(math.log10(v) + 1e-9)); m = v / 10 ** e
    sup = str(e).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return (f'{m:g} × ' if abs(m - 1) > 1e-9 else '') + '10' + sup
LX0, LX1 = 200, 560; lx = lambda v: LX0 + math.log10(v) / 11 * (LX1 - LX0)
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Bar chart on a logarithmic scale for one million examples with 100 features. Training work: about 2 times 10 to the 10 operations for logistic regression trained by gradient descent, 2 times 10 to the 8 for k-NN, which only computes means and standard deviations. Numbers kept: 101 for logistic regression, about 10 to the 8 for k-NN. Work per prediction: 100 for logistic regression, 10 to the 8 for k-NN.">']
for e in range(0, 12, 2):
    g.append(f'<line x1="{f(lx(10 ** e))}" y1="34" x2="{f(lx(10 ** e))}" y2="222" style="stroke:var(--line);opacity:.7"/>' + text(lx(10 ** e), 238, '1' if e == 0 else '10' + str(e).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')), 'sm', 'middle'))
g.append(text(380, 256, 'operations or numbers (logarithmic scale), for n = 10⁶ examples with d = 100 features', 'sm', 'middle'))
g.append(f'<g class="p-slate"><rect class="pd" x="200" y="8" width="14" height="12" rx="2"/></g>' + text(220, 18, 'eager: logistic regression', 'sm', 'start')
         + f'<g class="p-orange"><rect class="pd" x="400" y="8" width="14" height="12" rx="2"/></g>' + text(420, 18, 'lazy: k-NN', 'sm', 'start'))
for i, (lab, ve, vl, de, dl) in enumerate(COST):
    y0 = 44 + i * 62
    g.append(f'<g{" class=" + chr(34) + "f" + chr(34) if i else ""}>' + text(186, y0 + 26, lab, 'h', 'end', ' style="font-size:14px"'))
    for j, (v, col, desc) in enumerate([(ve, 'p-slate', de), (vl, 'p-orange', dl)]):
        yy = y0 + j * 24; w = max(lx(v) - LX0, 3)
        g.append(f'<g class="{col}"><rect class="pd" x="{LX0}" y="{yy}" width="{f(w)}" height="18" rx="3" style="opacity:.9"/></g>')
        lab_ = f'<tspan style="font-weight:700">{sci(v)}</tspan> · {desc}'
        g.append(text(LX0 + w - 6, yy + 14, lab_, 'sm', 'end', ' style="fill:#fff"') if w > 250 else text(LX0 + w + 6, yy + 14, lab_, 'sm', 'start'))
    g.append('</g>')
g.append('</svg>'); out['lazy'] = ''.join(g)

# =============== D. distance metrics (slides 100, 101) ===============
a, b = np.array([1, 2]), np.array([4, 6]); dd = b - a
nums['dist'] = dict(euclid=float(np.linalg.norm(dd)), manhattan=float(np.abs(dd).sum()), cheb=float(np.abs(dd).max()))
u, v = np.array([3.0, 1.0]), np.array([1.0, 2.0]); cosv = u @ v / np.linalg.norm(u) / np.linalg.norm(v)
B1, B2 = '1011010', '1001011'; ham = sum(c1 != c2 for c1, c2 in zip(B1, B2))
nums['dist'].update(cos=round(float(cosv), 4), angle=round(math.degrees(math.acos(cosv)), 1), cosdist=round(float(1 - cosv), 3), hamming=ham)
EU, MA, CH = 'p-blue', 'p-orange', 'p-purple'
g = ['<svg class="fig big" viewBox="0 0 640 270" role="img" aria-label="Left: points a = (1, 2) and b = (4, 6) on a grid; the straight line has length 5 (Euclidean), the walk along the grid 3 + 4 = 7 (Manhattan), and the larger of the two steps is 4 (Chebyshev). Middle: all points at distance 1 from a center form a circle for Euclidean distance, a diamond for Manhattan and a square for Chebyshev. Right: cosine distance compares directions, here two vectors 45 degrees apart; Hamming distance counts the positions where two bit strings differ, here 2.">']
GX, GY, GS = 22, 232, 34                      # grid origin (value 0 at pixel), pixels per unit
gx = lambda v: GX + v * GS; gy = lambda v: GY - v * GS
g.append(text(22, 18, 'Three ways from a to b', 'h', 'start', ' style="font-size:14px"'))
for i in range(0, 6): g.append(f'<line x1="{f(gx(i))}" y1="{f(gy(0))}" x2="{f(gx(i))}" y2="{f(gy(6))}" style="stroke:var(--line)"/>')
for j in range(0, 7): g.append(f'<line x1="{f(gx(0))}" y1="{f(gy(j))}" x2="{f(gx(5))}" y2="{f(gy(j))}" style="stroke:var(--line)"/>')
g.append(f'<g class="{MA} f"><path class="ps" d="M{f(gx(1))},{f(gy(2))}H{f(gx(4))}V{f(gy(6))}" style="fill:none;stroke-width:3"/></g>')
g.append(f'<g class="{CH} f"><path class="ps" d="M{f(gx(4) + 6)},{f(gy(2))}V{f(gy(6))}" style="fill:none;stroke-width:5;opacity:.85"/></g>')
g.append(f'<g class="{EU}"><line class="ps" x1="{f(gx(1))}" y1="{f(gy(2))}" x2="{f(gx(4))}" y2="{f(gy(6))}" style="stroke-width:3"/></g>')
g.append(dot(gx(1), gy(2), 'p-slate', 5) + dot(gx(4), gy(6), 'p-slate', 5) + text(gx(1) - 6, gy(2) + 18, 'a', 'lbl', 'middle', ' style="font-style:italic;font-size:15px"') + text(gx(4) - 10, gy(6) + 6, 'b', 'lbl', 'end', ' style="font-style:italic;font-size:15px"'))
g.append(f'<g class="{EU}">' + text(214, 60, 'Euclidean  5', 'pt h', 'start', ' style="font-size:13px"') + '</g>')
g.append(f'<g class="{MA} f">' + text(214, 82, 'Manhattan  3 + 4 = 7', 'pt h', 'start', ' style="font-size:13px"') + '</g>')
g.append(f'<g class="{CH} f">' + text(214, 104, 'Chebyshev  max(3, 4) = 4', 'pt h', 'start', ' style="font-size:13px"') + '</g>')
# middle: unit "circles"
CX, CY, CR = 290, 192, 54
g.append('<g class="f">' + text(CX, 128, 'Distance 1 from the center', 'h', 'middle', ' style="font-size:13px"'))
g.append(f'<g class="{CH}"><rect class="ps" x="{CX - CR}" y="{CY - CR}" width="{2 * CR}" height="{2 * CR}" style="fill:none;stroke-width:2.2"/></g>')
g.append(f'<g class="{EU}"><circle class="ps" cx="{CX}" cy="{CY}" r="{CR}" style="fill:none;stroke-width:2.6"/></g>')
g.append(f'<g class="{MA}"><path class="ps" d="M{CX},{CY - CR}L{CX + CR},{CY}L{CX},{CY + CR}L{CX - CR},{CY}z" style="fill:none;stroke-width:2.6"/></g>')
g.append(dot(CX, CY, 'p-slate', 4) + '</g>')
# right: cosine and Hamming
g.append('<g class="f">')
OX, OY, OS = 420, 116, 30
g.append(text(400, 18, 'Other data, other distances', 'h', 'start', ' style="font-size:14px"'))
g.append(f'<g class="p-teal">' + arrow(OX, OY, OX + u[0] * OS, OY - u[1] * OS, 'ps', 2.6) + '</g>' + f'<g class="p-teal">' + arrow(OX, OY, OX + v[0] * OS, OY - v[1] * OS, 'ps', 2.6) + '</g>')
a0, a1 = math.atan2(u[1], u[0]), math.atan2(v[1], v[0]); rr = 30
g.append(f'<path d="M{f(OX + rr * math.cos(a0))},{f(OY - rr * math.sin(a0))}A{rr},{rr} 0 0 0 {f(OX + rr * math.cos(a1))},{f(OY - rr * math.sin(a1))}" style="fill:none;stroke:var(--ink-2);stroke-width:1.4"/>')
g.append(text(OX + 36, OY - 20, f'{nums["dist"]["angle"]:g}°', 'sm', 'start', ' style="font-weight:700"'))
g.append(fo(510, 40, 126, 70, f'<b>Cosine</b><br>1 − cos θ = {nums["dist"]["cosdist"]:.2f}<br><span style="font-size:11px">direction only; for text, embeddings</span>', 12, 'ink', 'left'))
HX, HY, HW = 410, 172, 20
for r_, s_ in enumerate([B1, B2]):
    for i, ch in enumerate(s_):
        diff = B1[i] != B2[i]
        g.append(f'<rect x="{HX + i * HW}" y="{HY + r_ * 24}" width="{HW - 2}" height="20" rx="3" style="fill:{"var(--p-rose-soft)" if diff else "var(--sunk)"};stroke:{"var(--p-rose)" if diff else "var(--line)"}"/>'
                 + text(HX + i * HW + HW / 2 - 1, HY + r_ * 24 + 15, ch, 'sm', 'middle', ' style="font-family:var(--mono);font-weight:700"'))
g.append(fo(HX, 222, 220, 44, f'<b>Hamming</b>: {ham} positions differ<br><span style="font-size:11px">for binary or categorical features</span>', 12, 'ink', 'left'))
g.append('</g></svg>'); out['dist'] = ''.join(g)

# =============== the section's moons data (exactly as in the Python cell) ===============
Xm, ym = moons(n=300, noise=0.3, seed=0)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test=0.3, seed=0)
def kpred(Xt, yt, Qs, k):
    d = np.sqrt(((Qs[:, None, :] - Xt[None]) ** 2).sum(2)); return (yt[np.argsort(d, 1, kind='stable')[:, :k]].mean(1) > 0.5).astype(int)
ACC = {k: (accuracy(ytr, kpred(Xtr, ytr, Xtr, k)), accuracy(yte, kpred(Xtr, ytr, Xte, k))) for k in (1, 5, 15, 51, 151)}
nums['moons'] = {k: [round(a_, 3), round(b_, 3)] for k, (a_, b_) in ACC.items()}
assert abs(ACC[1][0] - 1) < 1e-12 and round(ACC[1][1], 3) == 0.911 and round(ACC[15][1], 3) == 0.922 and round(ACC[151][1], 3) == 0.733

# =============== E. regions at k = 1, 15, 151 (slides 104, 105) ===============
BOX = (-1.75, 2.75, -1.3, 1.8); PW, NXg = 192, 96
PH = PW * (BOX[3] - BOX[2]) / (BOX[1] - BOX[0]); NYg = int(round(NXg * PH / PW))
def regions(k, x0, y0):
    cw, ch = PW / NXg, PH / NYg
    xs = BOX[0] + (np.arange(NXg) + 0.5) / NXg * (BOX[1] - BOX[0]); ys = BOX[3] - (np.arange(NYg) + 0.5) / NYg * (BOX[3] - BOX[2])
    G_ = np.array([[a_, b_] for b_ in ys for a_ in xs]); lab = kpred(Xtr, ytr, G_, k).reshape(NYg, NXg)
    s = {0: [], 1: []}
    for j in range(NYg):
        i = 0
        while i < NXg:
            c = lab[j, i]; i0 = i
            while i < NXg and lab[j, i] == c: i += 1
            s[c].append(f'<rect x="{f(x0 + i0 * cw)}" y="{f(y0 + j * ch)}" width="{f((i - i0) * cw + 0.3)}" height="{f(ch + 0.3)}"/>')
    return ''.join(f'<g class="{CA if c == 0 else CB}" style="opacity:.2"><g class="pd">{"".join(s[c])}</g></g>' for c in (0, 1))
def mpts(x0, y0):
    px = lambda v: x0 + (v - BOX[0]) / (BOX[1] - BOX[0]) * PW; py = lambda v: y0 + (BOX[3] - v) / (BOX[3] - BOX[2]) * PH
    return ''.join(f'<g class="{CA if c == 0 else CB}">' + ''.join(f'<circle class="pd" cx="{f(px(a_))}" cy="{f(py(b_))}" r="2.3"/>' for (a_, b_), cc in zip(Xtr, ytr) if cc == c) + '</g>' for c in (0, 1))
g = [f'<svg class="fig big" viewBox="0 0 640 {int(PH) + 116}" role="img" aria-label="k-NN decision regions for the two-moons training data. k = 1: ragged regions with islands around single points, training accuracy 100%, test accuracy {100 * ACC[1][1]:.1f}%. k = 15: one smooth boundary that follows the moons, {100 * ACC[15][0]:.1f}% and {100 * ACC[15][1]:.1f}%. k = 151: an almost straight boundary that cuts through the moons, {100 * ACC[151][0]:.1f}% and {100 * ACC[151][1]:.1f}%.">']
PAN = [(1, 'k = 1', 'too flexible', 'p-rose', 'low bias, high variance'), (15, 'k = 15', 'about right', 'p-green', 'balanced'), (151, 'k = 151', 'too stiff', 'p-orange', 'high bias, low variance')]
for i, (k, ttl, verdict, vc, bv) in enumerate(PAN):
    x0, y0 = 14 + i * 212, 30
    s = [f'<g{" class=" + chr(34) + "f" + chr(34) if i else ""}>', text(x0 + 2, 20, ttl, 'h', 'start', ' style="font-size:15px"'), f'<g class="{vc}">' + text(x0 + PW - 2, 20, verdict, 'pt sm', 'end', ' style="font-weight:700"') + '</g>',
         regions(k, x0, y0), mpts(x0, y0), frame(x0, y0, PW, PH),
         text(x0 + PW / 2, y0 + PH + 20, f'train {100 * ACC[k][0]:.1f}% · test {100 * ACC[k][1]:.1f}%', 'sm', 'middle', ' style="font-family:var(--mono);font-weight:700"'),
         f'<g class="{vc}">' + text(x0 + PW / 2, y0 + PH + 40, bv, 'pt h', 'middle', ' style="font-size:14px"') + '</g>', '</g>']
    g.append(''.join(s))
yk = int(PH) + 102
g.append(dot(190, yk - 4, CA, 4) + text(200, yk, 'class 0', 'sm', 'start') + dot(280, yk - 4, CB, 4) + text(290, yk, 'class 1', 'sm', 'start') + text(370, yk, 'shading: the predicted class', 'sm', 'start'))
g.append('</svg>'); out['kreg'] = ''.join(g)

# =============== F. error against k: training, 5-fold cross-validation, test (slide 104) ===============
KS = np.arange(1, 152, 2)
perm = np.random.default_rng(0).permutation(len(Xtr)); FOLDS = np.array_split(perm, 5)
CVE, TRE, TEE = [], [], []
for k in KS:
    e = []
    for fi in range(5):
        va = FOLDS[fi]; tr = np.concatenate([FOLDS[j] for j in range(5) if j != fi])
        e.append(1 - accuracy(ytr[va], kpred(Xtr[tr], ytr[tr], Xtr[va], k)))
    CVE.append(np.mean(e)); TRE.append(1 - accuracy(ytr, kpred(Xtr, ytr, Xtr, k))); TEE.append(1 - accuracy(yte, kpred(Xtr, ytr, Xte, k)))
CVE, TRE, TEE = map(np.array, (CVE, TRE, TEE))
ib = int(np.argmin(CVE)); kb = int(KS[ib])
nums['cvk'] = dict(best_k=kb, cv_best=round(float(CVE[ib]), 3), test_at_best=round(float(TEE[ib]), 3), cv_k1=round(float(CVE[0]), 3), cv_k151=round(float(CVE[-1]), 3),
                   test_best_k=int(KS[np.argmin(TEE)]), test_min=round(float(TEE.min()), 3))
UX0, UX1, UY0, UY1, UTOP = 70, 530, 30, 200, 0.3
ux = lambda k: UX0 + (math.log10(151) - math.log10(k)) / math.log10(151) * (UX1 - UX0); uy = lambda v: UY1 - v / UTOP * (UY1 - UY0)
g = [f'<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Error of k-NN on the two-moons data against k, with k falling from 151 on the left to 1 on the right, so that the model gets more complex to the right. Training error falls to 0 at k = 1. The five-fold cross-validation error is lowest at k = {kb} ({CVE[ib]:.3f}) and rises at both ends. The test error, shown faintly, follows the same shape.">']
g.append(f'<line class="axis" x1="{UX0}" y1="{UY1}" x2="{UX1 + 14}" y2="{UY1}"/><line class="axis" x1="{UX0}" y1="{UY1}" x2="{UX0}" y2="{UY0 - 8}"/>')
g.append(f'<path d="M{UX1 + 14},{UY1 - 5} L{UX1 + 22},{UY1} L{UX1 + 14},{UY1 + 5}z" style="fill:var(--gray)"/>')
for v_ in (0, 0.1, 0.2, 0.3): g.append(text(UX0 - 8, uy(v_) + 4, f'{v_:g}', 'sm', 'end') + (f'<line x1="{UX0}" y1="{f(uy(v_))}" x2="{UX1}" y2="{f(uy(v_))}" style="stroke:var(--line);opacity:.5"/>' if v_ else ''))
for k in (151, 51, 15, 5, 1): g.append(text(ux(k), UY1 + 16, str(k), 'sm', 'middle', ' style="font-family:var(--mono)"'))
g.append(text(UX0 - 10, UY0 - 14, 'error rate', 'sm', 'start', ' style="font-weight:700"') + text((UX0 + UX1) / 2, UY1 + 36, 'number of neighbors k  (model complexity →)', 'h', 'middle', ' style="font-size:14px"'))
g.append(text(UX0, UY1 + 54, '← large k: underfitting, high bias', 'sm', 'start', ' style="font-style:italic"') + text(UX1, UY1 + 54, 'small k: overfitting, high variance →', 'sm', 'end', ' style="font-style:italic"'))
g.append(curve([(ux(k), uy(v_)) for k, v_ in zip(KS, TRE)], TR, 2.6))
g.append(curve([(ux(k), uy(v_)) for k, v_ in zip(KS, CVE)], VA, 3))
g.append(f'<g class="{TR}">' + text(UX1 + 8, uy(TRE[0]) - 8, 'training', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append(f'<g class="{VA}">' + text(UX1 + 8, uy(CVE[0]) - 2, 'cross-validation', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append('<g class="f">' + curve([(ux(k), uy(v_)) for k, v_ in zip(KS, TEE)], TE, 1.6, '5 4', 0.75) + f'<g class="{TE}" style="opacity:.85">' + text(UX1 + 8, uy(TEE[0]) + 12, 'test', 'pt sm', 'start') + '</g>'
         + dot(ux(kb), uy(CVE[ib]), VA, 11, ring=True) + f'<g class="{VA}"><line class="ps" x1="{f(ux(kb))}" y1="{f(uy(CVE[ib]) - 11)}" x2="{f(ux(kb))}" y2="{f(uy(0.27))}" style="stroke-width:1.2"/>'
         + text(ux(kb) + 4, uy(0.27) - 4, f'cross-validation picks k = {kb}', 'pt h', 'middle', ' style="font-size:14px;' + HALO + '"') + '</g></g>')
g.append('</svg>'); out['cvk'] = ''.join(g)

# =============== G. scaling: the motor example (slide 95) ===============
qm, m1, m2, sd = np.array([1500, 2.0]), np.array([1510, 8.0]), np.array([1700, 2.2]), np.array([500.0, 2.0])
raw1, raw2 = np.linalg.norm(m1 - qm), np.linalg.norm(m2 - qm); z1, z2 = np.linalg.norm((m1 - qm) / sd), np.linalg.norm((m2 - qm) / sd)
nums['scale'] = dict(raw1=round(float(raw1), 1), raw2=round(float(raw2), 1), z1=round(float(z1), 2), z2=round(float(z2), 2))
assert raw1 < raw2 and z2 < z1
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 224" role="img" aria-label="Left: the query motor and two stored motors in raw units, drawn with the same scale on both axes: the vibration differences almost vanish, and the nearest motor (distance 11.7) is the faulty one. Right: the same three motors in standard units: the healthy motor is nearest (0.41) and the faulty one is far (3.00).">']
# left: raw units, equal scale; x 1450..1750 over 250 px
RX0, RS = 30, 250 / 300; rx = lambda v: RX0 + (v - 1450) * RS; ry = lambda v: 150 - v * RS
g.append(text(30, 20, 'Raw units, same scale on both axes', 'h', 'start', ' style="font-size:14px"'))
g.append(f'<line class="axis" x1="{RX0}" y1="150" x2="{RX0 + 256}" y2="150"/>')
for v_ in (1500, 1600, 1700): g.append(f'<line x1="{f(rx(v_))}" y1="150" x2="{f(rx(v_))}" y2="154" style="stroke:var(--ink-2)"/>' + text(rx(v_), 168, str(v_), 'sm', 'middle'))
g.append(text(RX0 + 128, 186, 'speed (rpm)', 'sm', 'middle'))
g.append(f'<circle cx="{f(rx(1500))}" cy="{f(ry(2))}" r="{f(raw1 * RS)}" style="fill:var(--p-gold-soft);stroke:var(--p-gold);stroke-width:1.6;stroke-dasharray:3 3"/>')
g.append(dot(rx(1510), ry(8), 'p-rose', 6) + dot(rx(1700), ry(2.2), 'p-green', 6) + qmark(rx(1500), ry(2), 7))
g.append(f'<line x1="{f(rx(1505))}" y1="{f(ry(8) - 6)}" x2="{f(rx(1520))}" y2="96" style="stroke:var(--ink-2);stroke-width:1"/>' + f'<g class="p-rose">' + text(rx(1522), 92, 'motor 1, faulty: 11.7', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append(f'<line x1="{f(rx(1700))}" y1="{f(ry(2.2) - 6)}" x2="{f(rx(1700))}" y2="118" style="stroke:var(--ink-2);stroke-width:1"/>' + f'<g class="p-green">' + text(rx(1700), 112, 'motor 2, healthy: 200', 'pt sm', 'middle', ' style="font-weight:700"') + '</g>')
g.append(text(30, 204, 'Vibration (0 to 10 mm/s) is a sliver:', 'sm', 'start') + text(30, 218, 'speed decides every distance.', 'sm', 'start'))
# right: standard units, centered on the query
SX0, SY0, SS = 470, 196, 38; sx = lambda v: SX0 + v * SS; sy = lambda v: SY0 - v * SS
g.append('<g class="f">' + text(350, 20, 'Standard units (σ = 500 rpm, 2 mm/s)', 'h', 'start', ' style="font-size:14px"'))
g.append(f'<line class="axis" x1="{f(sx(-2.6))}" y1="{f(sy(0))}" x2="{f(sx(2.8))}" y2="{f(sy(0))}"/><line class="axis" x1="{f(sx(0))}" y1="{f(sy(-0.6))}" x2="{f(sx(0))}" y2="{f(sy(3.9))}"/>')
for v_ in (-2, -1, 1, 2): g.append(f'<line x1="{f(sx(v_))}" y1="{f(sy(0))}" x2="{f(sx(v_))}" y2="{f(sy(0) + 4)}" style="stroke:var(--ink-2)"/>' + text(sx(v_), sy(0) + 16, str(v_), 'sm', 'middle'))
for v_ in (1, 2, 3): g.append(f'<line x1="{f(sx(0))}" y1="{f(sy(v_))}" x2="{f(sx(0) - 4)}" y2="{f(sy(v_))}" style="stroke:var(--ink-2)"/>' + text(sx(0) - 7, sy(v_) + 4, str(v_), 'sm', 'end'))
g.append(text(sx(2.8), sy(0) - 6, 'speed', 'sm', 'end') + text(sx(0) + 6, sy(3.9) + 4, 'vibration', 'sm', 'start'))
g.append(f'<circle cx="{f(sx(0))}" cy="{f(sy(0))}" r="{f(z2 * SS)}" style="fill:var(--p-gold-soft);stroke:var(--p-gold);stroke-width:1.6;stroke-dasharray:3 3"/>')
d1, d2 = (m1 - qm) / sd, (m2 - qm) / sd
g.append(dot(sx(d1[0]), sy(d1[1]), 'p-rose', 6.5) + dot(sx(d2[0]), sy(d2[1]), 'p-green', 6.5) + qmark(sx(0), sy(0), 7))
g.append(f'<g class="p-rose">' + text(sx(d1[0]) + 10, sy(d1[1]) + 4, f'motor 1: {z1:.2f}', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append(f'<g class="p-green">' + text(sx(d2[0]) + 8, sy(d2[1]) - 10, f'motor 2: {z2:.2f}', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g></g>')
g.append('</svg>'); out['scale'] = bigger(''.join(g), 13.5)

# =============== H. weighted votes (slide 102) ===============
WD, WL = [1.0, 2.0, 4.0], [0, 1, 1]
plain = [WL.count(0), WL.count(1)]; wtd = [sum(1 / d_ for d_, l_ in zip(WD, WL) if l_ == c) for c in (0, 1)]
nums['weight'] = dict(plain=plain, weighted=[round(w_, 3) for w_ in wtd])
assert plain[1] > plain[0] and wtd[0] > wtd[1]
g = ['<svg class="fig big c4-h15" viewBox="0 0 600 196" role="img" aria-label="Left: a query and its three nearest neighbors at distances 1 (class A), 2 and 4 (class B). Right: a plain vote gives B 2 to 1; with weights 1 over distance, A gets 1.0 and B gets 0.5 + 0.25 = 0.75, so A wins.">']
WX0, WY0, WS = 34, 104, 58
g.append(qmark(WX0, WY0, 8))
for d_, l_, ang in zip(WD, WL, [-20, 25, -8]):
    px_, py_ = WX0 + d_ * WS * math.cos(math.radians(ang)), WY0 + d_ * WS * math.sin(math.radians(ang))
    g.append(f'<line x1="{WX0}" y1="{WY0}" x2="{f(px_)}" y2="{f(py_)}" style="stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:4 3"/>' + mark(px_, py_, l_, 12)
             + text(WX0 + 0.6 * (px_ - WX0), WY0 + 0.6 * (py_ - WY0) + (18 if ang > 0 else -9), f'd = {d_:g}', 'sm', 'middle', ' style="font-weight:700;font-size:14px;font-style:italic;' + HALO + '"'))
BX0, BS = 380, 85
for gi, (ttl, vals, fmt) in enumerate([('plain vote', plain, '{:g}'), ('weight 1 / d', wtd, '{:.2f}')]):
    y0 = 36 + gi * 82
    s = [f'<g{" class=" + chr(34) + "f" + chr(34) if gi else ""}>', text(BX0 - 12, y0 + 22, ttl, 'h', 'end', ' style="font-size:14px"')]
    for c in (0, 1):
        w_ = vals[c] * BS; yy = y0 + c * 26
        s.append(f'<g class="{CA if c == 0 else CB}"><rect class="pd" x="{BX0}" y="{yy}" width="{f(w_)}" height="20" rx="3"/></g>' + text(BX0 + w_ + 6, yy + 15, ('A ' if c == 0 else 'B ') + fmt.format(vals[c]), 'sm', 'start', ' style="font-weight:700"'))
    win = 0 if vals[0] > vals[1] else 1
    s.append(f'<g class="{CA if win == 0 else CB}">' + text(BX0 - 12, y0 + 48, f'{"A" if win == 0 else "B"} wins', 'pt h', 'end', ' style="font-size:15px"') + '</g></g>')
    g.append(''.join(s))
g.append('</svg>'); out['weight'] = ''.join(g)

# =============== I. k-NN regression (slide 103) ===============
R = np.random.default_rng(3); nr = 25
xr = np.sort(R.uniform(0, 1, nr)); yr = np.sin(2 * np.pi * xr) + 0.25 * R.normal(size=nr)
xg = np.linspace(0, 1, 801)
def kreg(k, xs): return np.array([yr[np.argsort(np.abs(xr - x_), kind='stable')[:k]].mean() for x_ in xs])
xt = R.uniform(0, 1, 400); yt = np.sin(2 * np.pi * xt) + 0.25 * R.normal(size=400)
nums['regr'] = {k: round(float(np.mean((kreg(k, xt) - yt) ** 2)), 3) for k in (1, 5, 25)}
RX0, RX1, RY0, RY1 = 40, 620, 26, 206; rxp = lambda v: RX0 + v * (RX1 - RX0); ryp = lambda v: (RY0 + RY1) / 2 - v / 1.6 * (RY1 - RY0) / 2
g = [f'<svg class="fig big" viewBox="0 0 640 240" role="img" aria-label="k-NN regression on 25 noisy samples of a sine wave. With k = 1 the prediction is a staircase that jumps at every point and copies the noise (test MSE {nums["regr"][1]}). With k = 5 it is a smoother staircase that follows the sine wave (test MSE {nums["regr"][5]}).">']
g.append(f'<line class="axis" x1="{RX0}" y1="{f(ryp(0))}" x2="{RX1}" y2="{f(ryp(0))}"/><line class="axis" x1="{RX0}" y1="{RY0}" x2="{RX0}" y2="{RY1}"/>')
g.append(text(RX1, ryp(0) - 6, 'x', 'sm', 'end', ' style="font-style:italic"') + text(RX0 + 6, RY0 + 2, 'y', 'sm', 'start', ' style="font-style:italic"'))
g.append(curve([(rxp(a_), ryp(math.sin(2 * math.pi * a_))) for a_ in xg[::8]], 'p-slate', 1.4, '5 4', 0.8))
k1, k5 = kreg(1, xg), kreg(5, xg)
g.append(curve([(rxp(a_), ryp(b_)) for a_, b_ in zip(xg, k1)], 'p-orange', 1.6, None, 0.85))
g.append('<g class="f">' + curve([(rxp(a_), ryp(b_)) for a_, b_ in zip(xg, k5)], 'p-blue', 3) + '</g>')
g.append(''.join(dot(rxp(a_), ryp(b_), TR, 4) for a_, b_ in zip(xr, yr)))
g.append(f'<g class="p-orange"><line class="ps" x1="360" y1="10" x2="384" y2="10" style="stroke-width:2"/></g>' + text(390, 14, 'k = 1', 'sm', 'start', ' style="font-weight:700"'))
g.append(f'<g class="p-blue f"><line class="ps" x1="444" y1="10" x2="468" y2="10" style="stroke-width:3"/>' + text(474, 14, 'k = 5', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
g.append(f'<g class="p-slate"><line class="ps" x1="528" y1="10" x2="552" y2="10" style="stroke-width:1.6;stroke-dasharray:5 4"/></g>' + text(558, 14, 'true curve', 'sm', 'start'))
g.append('</svg>'); out['regr'] = ''.join(g)

# =============== J. the curse of dimensionality (slide 105) ===============
R = np.random.default_rng(0); DIMS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]; RAT = []
for dim in DIMS:
    r_ = []
    for _ in range(20):
        P_ = R.uniform(size=(1000, dim)); q_ = R.uniform(size=dim); dq = np.sqrt(((P_ - q_) ** 2).sum(1)); r_.append(dq.min() / dq.max())
    RAT.append(float(np.mean(r_)))
SIDE = [0.01 ** (1 / dd_) for dd_ in DIMS]
nums['curse'] = dict(ratio={dd_: round(r_, 3) for dd_, r_ in zip(DIMS, RAT)}, side={dd_: round(s_, 3) for dd_, s_ in zip(DIMS, SIDE)})
CX0, CX1, CY0, CY1 = 70, 540, 20, 200; cx = lambda dd_: CX0 + math.log10(dd_) / 3 * (CX1 - CX0); cy = lambda v: CY1 - v * (CY1 - CY0)
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="Against the number of features, from 1 to 1000 on a logarithmic scale: the ratio of the nearest to the farthest distance from a query to 1000 random points rises from near 0 toward 1, and the side of the cube that holds 1% of the data rises from 0.01 toward 1. In many dimensions the nearest point is almost as far as the farthest, and a neighborhood covers almost the whole range of every feature.">']
g.append(f'<line class="axis" x1="{CX0}" y1="{CY1}" x2="{CX1}" y2="{CY1}"/><line class="axis" x1="{CX0}" y1="{CY1}" x2="{CX0}" y2="{CY0 - 6}"/>')
for v_ in (0, 0.25, 0.5, 0.75, 1): g.append(text(CX0 - 8, cy(v_) + 4, f'{v_:g}', 'sm', 'end') + (f'<line x1="{CX0}" y1="{f(cy(v_))}" x2="{CX1}" y2="{f(cy(v_))}" style="stroke:var(--line);opacity:.5"/>' if v_ else ''))
for dd_ in (1, 10, 100, 1000): g.append(text(cx(dd_), CY1 + 16, str(dd_), 'sm', 'middle', ' style="font-family:var(--mono)"'))
g.append(text((CX0 + CX1) / 2, CY1 + 36, 'number of features d', 'h', 'middle', ' style="font-size:14px"'))
g.append(curve([(cx(dd_), cy(r_)) for dd_, r_ in zip(DIMS, RAT)], 'p-blue', 3) + ''.join(dot(cx(dd_), cy(r_), 'p-blue', 3.6) for dd_, r_ in zip(DIMS, RAT)))
g.append(f'<g class="p-blue">' + text(CX1 + 6, cy(RAT[-1]) + 16, 'nearest ÷ farthest', 'pt sm', 'start', ' style="font-weight:700"') + '</g>')
for dd_ in (2, 100):
    r_ = RAT[DIMS.index(dd_)]; g.append(f'<g class="p-blue">' + text(cx(dd_) + 6, cy(r_) + (16 if dd_ == 2 else -10), f'{r_:.2f}', 'pt sm', 'start', ' style="font-weight:700;' + HALO + '"') + '</g>')
g.append('<g class="f">' + curve([(cx(dd_), cy(s_)) for dd_, s_ in zip(DIMS, SIDE)], 'p-orange', 2.6, '6 4') + f'<g class="p-orange">' + text(CX1 + 6, cy(SIDE[-1]) - 2, 'edge of a cube', 'pt sm', 'start', ' style="font-weight:700"') + text(CX1 + 6, cy(SIDE[-1]) + 12, 'holding 1% of data', 'pt sm', 'start', ' style="font-weight:700"')
         + text(cx(10) - 4, cy(SIDE[DIMS.index(10)]) - 10, f'{SIDE[DIMS.index(10)]:.2f}', 'pt sm', 'end', ' style="font-weight:700;' + HALO + '"') + '</g></g>')
g.append(text(CX0, 250, '1000 random points in the unit cube; mean over 20 random queries', 'sm', 'start', ' style="font-style:italic"'))
g.append('</svg>'); out['curse'] = ''.join(g)

# =============== K. the algorithm as a flowchart (slide 93) ===============
def fbox(x, y, w, h, col, lines, shape='rect', fs=13):
    if shape == 'oval': sh = f'<ellipse class="pf" cx="{f(x)}" cy="{f(y)}" rx="{f(w / 2)}" ry="{f(h / 2)}" style="stroke-width:1.8"/>'
    elif shape == 'para':
        k = 9; sh = f'<path class="pf" d="M{f(x - w / 2 + k)},{f(y - h / 2)}H{f(x + w / 2 + k)}L{f(x + w / 2 - k)},{f(y + h / 2)}H{f(x - w / 2 - k)}z" style="stroke-width:1.8"/>'
    else: sh = f'<rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="7" style="stroke-width:1.8"/>'
    y0 = y - (len(lines) - 1) * fs * 0.6 + fs * 0.36
    return f'<g class="{col}">{sh}' + ''.join(text(x, y0 + i * fs * 1.2, ln, 'pt h' if i == 0 else 'pt', 'middle', f' style="font-size:{fs}px"') for i, ln in enumerate(lines)) + '</g>'
def farr(x1, y1, x2, y2): return f'<g class="p-slate">{arrow(x1, y1, x2, y2, "ps", 1.8, 8)}</g>'
R1, R2 = 62, 182
FL1 = [(52, 'p-green', ['Start'], 'oval', 78), (174, 'p-gold', ['Input', 'query q and k'], 'para', 118),
       (312, 'p-blue', ['Distance from q', 'to every stored point'], 'rect', 138), (458, 'p-blue', ['Sort the', 'distances'], 'rect', 112),
       (580, 'p-blue', ['Keep the', 'k nearest'], 'rect', 104)]
FL2 = [(580, 'p-blue', ['Read their', 'k labels'], 'rect', 104), (446, 'p-blue', ['Vote: most', 'common label'], 'rect', 124),
       (306, 'p-gold', ['Output', 'class of q'], 'para', 118), (184, 'p-green', ['End'], 'oval', 78)]
g = ['<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="Flowchart of a k-NN prediction. Start; input the query q and k; compute the distance from q to every stored point; sort the distances; keep the k nearest; read their k labels; vote for the most common label; output the class of q; end. For regression the vote is replaced by an average.">']
for row, y in ((FL1, R1), (FL2, R2)):
    for i, (x, col, lines, shp, w) in enumerate(row):
        if i:
            xp, wp = row[i - 1][0], row[i - 1][4]
            g.append(farr(xp + wp / 2 + 2, y, x - w / 2 - 4, y) if x > xp else farr(xp - wp / 2 - 2, y, x + w / 2 + 6, y))
g.append(farr(580, R1 + 24, 580, R2 - 26))
for row, y in ((FL1, R1), (FL2, R2)):
    for i, (x, col, lines, shp, w) in enumerate(row):
        g.append(('<g class="f">' if row is FL2 else '') + fbox(x, y, w, 46 if shp != 'oval' else 36, col, lines, shp) + ('</g>' if row is FL2 else ''))
g.append('<g class="f">' + text(20, 226, 'Regression: replace the vote by the average of the k targets.', 'sm', 'start', ' style="font-size:13px;font-style:italic"') + '</g>')
g.append('</svg>'); out['flow'] = ''.join(g)

# =============== L. training: four steps and what is missing (slides 94, 96, 97) ===============
STEPS = [('p-teal', '1  Collect', ['labeled examples', '(xᵢ, yᵢ), i = 1 … n']), ('p-blue', '2  Scale', ['μ and σ of every', 'feature, from the', 'training data']),
         ('p-gold', '3  Choose', ['k, the distance and', 'the vote, by', 'cross-validation']), ('p-purple', '4  Store', ['every scaled', 'example and', 'its label'])]
g = ['<svg class="fig big" viewBox="0 0 640 252" role="img" aria-label="The training phase of k-NN in four steps: collect labeled examples, compute the mean and standard deviation of every feature from the training data, choose k, the distance and the vote by cross-validation, and store every scaled example with its label. There is no cost function, no gradient, no iterative update and no learned weight.">']
for i, (col, ttl, body) in enumerate(STEPS):
    x0 = 8 + i * 160
    g.append(f'<g class="{col}{" f" if i else ""}"><rect class="pf" x="{x0}" y="10" width="140" height="108" rx="10" style="stroke-width:1.8"/>'
             + text(x0 + 12, 36, ttl, 'pt h', 'start', ' style="font-size:16px"')
             + ''.join(text(x0 + 12, 62 + j * 18, b, '', 'start', ' style="font-size:13.5px;fill:var(--ink)"') for j, b in enumerate(body)) + '</g>')
    if i: g[-1] = g[-1].replace(f'<g class="{col} f">', f'<g class="f">{farr(x0 - 18, 64, x0 - 3, 64)}<g class="{col}">', 1) + '</g>'
g.append('<g class="f">' + text(8, 156, 'There is', 'h', 'start', ' style="font-size:16px"'))
for i, w_ in enumerate(['no cost function', 'no gradient', 'no iterative update', 'no learned weight']):
    x0, yb = 110 + (i % 2) * 230, 143 + (i // 2) * 28
    g.append(f'<g class="p-rose"><path class="ps" d="M{x0},{yb}l14,14M{x0 + 14},{yb}l-14,14" style="stroke-width:3.4;stroke-linecap:round"/></g>' + text(x0 + 24, yb + 13, w_, '', 'start', ' style="font-size:15px;fill:var(--ink)"'))
g.append(text(320, 216, 'Preprocess and store: that is the whole training phase.', 'h', 'middle', ' style="font-size:16px"'))
g.append(text(320, 240, 'k-NN is a lazy learner.', 'sm', 'middle', ' style="font-size:14px"') + '</g>')
g.append('</svg>'); out['train'] = ''.join(g)

# =============== M. eager versus lazy as two timelines (slide 98; schematic) ===============
g = ['<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="Two timelines, schematic and not to scale. Eager learning, such as logistic regression: a long training block that fits the weights, then many quick predictions. Lazy learning, k-NN: almost no training, only storing the data, then a long block of work at every prediction, a distance to every stored example.">']
TL0, TL1 = 150, 626
for y, ttl, sub in ((62, 'Eager', 'logistic regression'), (158, 'Lazy', 'k-NN')):
    g.append(text(8, y + 4, ttl, 'h', 'start', ' style="font-size:16px"') + text(8, y + 22, sub, 'sm', 'start', ' style="font-size:13px"'))
    g.append(f'<line x1="{TL0}" y1="{y + 20}" x2="{TL1}" y2="{y + 20}" style="stroke:var(--line);stroke-width:1.2"/>')
g.append(f'<g class="p-slate"><rect class="pd" x="{TL0}" y="44" width="300" height="34" rx="5" style="opacity:.85"/></g>' + text(TL0 + 150, 66, 'training: fit the weights', 'h', 'middle', ' style="fill:#fff;font-size:14px"'))
for i in range(6): g.append(f'<g class="p-slate"><rect class="pd" x="{TL0 + 318 + i * 26}" y="44" width="7" height="34" rx="2"/></g>')
g.append(text(TL1, 98, 'predictions: one dot product each', 'sm', 'end', ' style="font-size:13px"'))
g.append(text(TL0, 98, 'slow, once', 'sm', 'start', ' style="font-size:13px"'))
g.append('<g class="f">' + f'<g class="p-orange"><rect class="pd" x="{TL0}" y="140" width="12" height="34" rx="2"/></g>' + text(TL0 + 6, 132, 'store', 'sm', 'middle', ' style="font-size:13px"'))
for i in range(4): g.append(f'<g class="p-orange"><rect class="pd" x="{TL0 + 28 + i * 112}" y="140" width="96" height="34" rx="5" style="opacity:.9"/></g>' + text(TL0 + 76 + i * 112, 162, 'predict', 'h', 'middle', ' style="fill:#fff;font-size:14px"'))
g.append(text(TL0 + 28, 194, 'every prediction: a distance to every stored example', 'sm', 'start', ' style="font-size:13px"') + '</g>')
g.append(f'<g class="p-slate">{arrow(TL0, 222, TL1, 222, "ps", 1.4, 8)}</g>' + text(TL1 - 4, 216, 'time', 'sm', 'end', ' style="font-size:13px"') + text(TL0, 216, 'schematic, not to scale', 'sm', 'start', ' style="font-size:12px;font-style:italic"'))
g.append('</svg>'); out['timeline'] = ''.join(g)

# =============== N. nine distances as tiles (slides 100, 101) ===============
mink3 = float((np.abs(dd) ** 3).sum() ** (1 / 3))
SA, SB = set('abcd'), set('cde')
jac = 1 - len(SA & SB) / len(SA | SB); dice = 1 - 2 * len(SA & SB) / (len(SA) + len(SB))
Rearth = 6371.0
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(math.radians, (la1, lo1, la2, lo2))
    h_ = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * Rearth * math.asin(math.sqrt(h_))
hv = hav(0, 0, 1, 0)
nums['dist'].update(mink3=round(mink3, 2), jaccard=round(jac, 2), dice=round(dice, 2), haversine_km=round(hv, 1))
TW, TH = 206, 100
def tile(i, title, col, draw, lines):
    r_, c_ = divmod(i, 3); x0, y0 = 4 + c_ * (TW + 6), 4 + r_ * (TH + 6)
    s = f'<rect x="{x0}" y="{y0}" width="{TW}" height="{TH}" rx="8" style="fill:var(--surface);stroke:var(--line)"/>'
    s += f'<g class="{col}">' + text(x0 + 8, y0 + 18, title, 'pt h', 'start', ' style="font-size:14px"') + '</g>'
    s += text(x0 + 8, y0 + 38, lines[0], '', 'start', ' style="font-size:12.5px;fill:var(--ink)"')
    s += f'<g transform="translate({x0 + 8},{y0 + 44}) scale(0.7) translate({-(x0 + 8)},{-(y0 + 26)})">' + draw(x0 + 8, y0 + 26) + '</g>'
    s += ''.join(text(x0 + 90, y0 + 66 + j * 21, ln, '', 'start', ' style="font-size:12.5px;fill:var(--ink)' + (';font-weight:700' if j == len(lines) - 2 else '') + '"') for j, ln in enumerate(lines[1:]))
    return s
def mini_ab(path_d, col, sw=3):
    def dr(x, y):
        S = 11; gx_ = lambda v: x + 6 + v * S; gy_ = lambda v: y + 70 - v * S
        s = ''.join(f'<line x1="{f(gx_(i))}" y1="{f(gy_(0))}" x2="{f(gx_(i))}" y2="{f(gy_(6))}" style="stroke:var(--line);opacity:.6"/>' for i in range(6))
        s += ''.join(f'<line x1="{f(gx_(0))}" y1="{f(gy_(j))}" x2="{f(gx_(5))}" y2="{f(gy_(j))}" style="stroke:var(--line);opacity:.6"/>' for j in range(7))
        s += f'<g class="{col}"><path class="ps" d="{path_d(gx_, gy_)}" style="fill:none;stroke-width:{sw}"/></g>'
        s += dot(gx_(1), gy_(2), 'p-slate', 3.6) + dot(gx_(4), gy_(6), 'p-slate', 3.6)
        return s
    return dr
def d_mink(x, y):
    cx_, cy_, R_ = x + 40, y + 36, 32; s = ''
    for p_, col in ((0.5, 'p-rose'), (1, 'p-orange'), (2, 'p-blue')):
        pts = []
        for t_ in np.linspace(0, 2 * math.pi, 161):
            c_, s_ = math.cos(t_), math.sin(t_); nrm = (abs(c_) ** p_ + abs(s_) ** p_) ** (1 / p_)
            pts.append((cx_ + R_ * c_ / nrm, cy_ - R_ * s_ / nrm))
        s += f'<g class="{col}"><path class="ps" d="{path(pts)}z" style="fill:none;stroke-width:2"/></g>'
    s += f'<g class="p-purple"><rect class="ps" x="{cx_ - R_}" y="{cy_ - R_}" width="{2 * R_}" height="{2 * R_}" style="fill:none;stroke-width:2"/></g>'
    return s
def d_cos(x, y):
    ox, oy, S = x + 6, y + 66, 26
    return (f'<g class="p-teal">' + arrow(ox, oy, ox + u[0] * S, oy - u[1] * S, 'ps', 2.4, 7) + arrow(ox, oy, ox + v[0] * S, oy - v[1] * S, 'ps', 2.4, 7) + '</g>'
            + f'<path d="M{f(ox + 22 * math.cos(a0))},{f(oy - 22 * math.sin(a0))}A22,22 0 0 0 {f(ox + 22 * math.cos(a1))},{f(oy - 22 * math.sin(a1))}" style="fill:none;stroke:var(--ink-2);stroke-width:1.3"/>'
            + text(ox + 30, oy - 18, 'θ', 'sm', 'start', ' style="font-style:italic;font-size:16px"'))
def d_ham(x, y):
    s = ''
    for r_, s_ in enumerate([B1, B2]):
        for i, ch in enumerate(s_):
            diff = B1[i] != B2[i]
            s += (f'<rect x="{x + i * 13}" y="{y + 14 + r_ * 18}" width="12" height="15" rx="2" style="fill:{"var(--p-rose-soft)" if diff else "var(--sunk)"};stroke:{"var(--p-rose)" if diff else "var(--line)"}"/>'
                  + text(x + i * 13 + 6, y + 26 + r_ * 18, ch, '', 'middle', ' style="font:700 10px var(--mono);fill:var(--ink)"'))
    return s
def d_sets(x, y):
    return (f'<g class="p-blue"><circle class="pf" cx="{x + 28}" cy="{y + 38}" r="26" style="fill-opacity:.55"/></g><g class="p-gold"><circle class="pf" cx="{x + 58}" cy="{y + 38}" r="22" style="fill-opacity:.55"/></g>'
            + text(x + 16, y + 42, 'a b', 'sm', 'middle', ' style="font-size:15px"') + text(x + 43, y + 42, 'c d', 'sm', 'middle', ' style="font-size:15px;font-weight:700"') + text(x + 68, y + 42, 'e', 'sm', 'middle', ' style="font-size:15px"')
            + text(x + 10, y + 74, 'A', 'h', 'middle', ' style="font-size:15px"') + text(x + 78, y + 74, 'B', 'h', 'middle', ' style="font-size:15px"'))
def d_globe(x, y):
    cx_, cy_, R_ = x + 40, y + 36, 32
    return (f'<circle cx="{cx_}" cy="{cy_}" r="{R_}" style="fill:var(--sunk);stroke:var(--ink-2);stroke-width:1.2"/>'
            + f'<ellipse cx="{cx_}" cy="{cy_}" rx="{R_}" ry="9" style="fill:none;stroke:var(--line)"/><ellipse cx="{cx_}" cy="{cy_}" rx="12" ry="{R_}" style="fill:none;stroke:var(--line)"/>'
            + f'<g class="p-green"><path class="ps" d="M{cx_ - 20},{cy_ + 6}Q{cx_ - 2},{cy_ - 30} {cx_ + 20},{cy_ - 12}" style="fill:none;stroke-width:2.6"/></g>'
            + dot(cx_ - 20, cy_ + 6, 'p-slate', 3.4) + dot(cx_ + 20, cy_ - 12, 'p-slate', 3.4))
TILES = [('Euclidean', 'p-blue', mini_ab(lambda X, Y: f'M{f(X(1))},{f(Y(2))}L{f(X(4))},{f(Y(6))}', 'p-blue'), ['√ Σ (aⱼ − bⱼ)²', '√(3² + 4²) = 5']),
         ('Manhattan', 'p-orange', mini_ab(lambda X, Y: f'M{f(X(1))},{f(Y(2))}H{f(X(4))}V{f(Y(6))}', 'p-orange'), ['Σ |aⱼ − bⱼ|', '3 + 4 = 7']),
         ('Chebyshev', 'p-purple', mini_ab(lambda X, Y: f'M{f(X(4))},{f(Y(2))}V{f(Y(6))}', 'p-purple', 4), ['maxⱼ |aⱼ − bⱼ|', 'max(3, 4) = 4']),
         ('Minkowski', 'p-slate', d_mink, ['(Σ |aⱼ − bⱼ|ᵖ)^(1/p)', 'p = 1, 2, ∞: above', f'p = 3: {mink3:.2f}']),
         ('Cosine', 'p-teal', d_cos, ['1 − cos θ', 'direction only', f'θ = 45°: {1 - cosv:.2f}']),
         ('Hamming', 'p-rose', d_ham, ['count positions that differ', 'bits, categories', f'distance = {ham}']),
         ('Jaccard', 'p-blue', d_sets, ['1 − |A ∩ B| / |A ∪ B|', 'sets, tags', f'1 − 2/5 = {jac:.2f}']),
         ('Haversine', 'p-green', d_globe, ['distance along the Earth', 'latitude, longitude', f'1° lat. = {hv:.0f} km']),
         ('Sørensen–Dice', 'p-gold', d_sets, ['1 − 2|A ∩ B| / (|A| + |B|)', 'sets, image masks', f'1 − 4/7 = {dice:.2f}'])]
g = [f'<svg class="fig big xl" viewBox="0 0 640 322" role="img" aria-label="Nine distances, one per tile. For the points a = (1, 2) and b = (4, 6): Euclidean 5, Manhattan 7, Chebyshev 4, Minkowski with p = 3 {mink3:.2f}. Cosine distance compares directions: 0.29 for two vectors 45 degrees apart. Hamming counts differing positions: 2. Jaccard and Sørensen-Dice compare sets: for A = a, b, c, d and B = c, d, e they give {jac:.2f} and {dice:.2f}. Haversine is the distance along the Earth: one degree of latitude is {hv:.0f} km.">']
for r_ in range(3):
    g.append(('<g class="f">' if r_ else '<g>') + ''.join(tile(3 * r_ + c_, *TILES[3 * r_ + c_]) for c_ in range(3)) + '</g>')
g.append('</svg>'); out['distgrid'] = ''.join(g)

# =============== O. how far you reach for 10% of the data (slide 105) ===============
E10 = {d_: 0.1 ** (1 / d_) for d_ in (1, 2, 3, 10, 100)}
nums['reach10'] = {d_: round(v_, 3) for d_, v_ in E10.items()}
g = [f'<svg class="fig big" viewBox="0 0 640 236" role="img" aria-label="To hold 10% of uniformly spread data, a box around the query needs an edge of {E10[1]:.2f} of the range with 1 feature, {E10[2]:.2f} with 2, {E10[3]:.2f} with 3, and {E10[100]:.2f} with 100 features: almost the whole range of every feature.">']
g.append(text(320, 18, 'The edge of a box that holds 10% of the data', 'h', 'middle', ' style="font-size:15px"'))
U_ = 120
def lab(x, d_, txt):
    return text(x, 214, txt, 'h', 'middle', ' style="font-size:14px"') + f'<g class="p-gold">' + text(x, 232, f'edge {E10[d_]:.2f}', 'pt h', 'middle', ' style="font-size:14px"') + '</g>'
x0 = 20; y0 = 130
g.append(f'<line x1="{x0}" y1="{y0}" x2="{x0 + U_}" y2="{y0}" style="stroke:var(--ink-2);stroke-width:2"/>'
         + f'<g class="p-gold"><line class="ps" x1="{f(x0 + 50)}" y1="{y0}" x2="{f(x0 + 50 + E10[1] * U_)}" y2="{y0}" style="stroke-width:9"/></g>' + lab(x0 + U_ / 2, 1, '1 feature'))
x0 = 180; y0 = 66
g.append('<g class="f">' + f'<rect x="{x0}" y="{y0}" width="{U_}" height="{U_}" style="fill:var(--sunk);stroke:var(--ink-2);stroke-width:1.4"/>'
         + f'<g class="p-gold"><rect class="pf" x="{f(x0 + U_ / 2 - E10[2] * U_ / 2)}" y="{f(y0 + U_ / 2 - E10[2] * U_ / 2)}" width="{f(E10[2] * U_)}" height="{f(E10[2] * U_)}" style="stroke-width:2"/></g>' + lab(x0 + U_ / 2, 2, '2 features') + '</g>')
def cube(x, y, s, cls, st):
    o = s * 0.38
    return (f'<g class="{cls}"><path class="pf" d="M{f(x)},{f(y)}h{f(s)}v{f(s)}h{f(-s)}z M{f(x)},{f(y)}l{f(o)},{f(-o)}h{f(s)}l{f(-o)},{f(o)}z M{f(x + s)},{f(y)}l{f(o)},{f(-o)}v{f(s)}l{f(-o)},{f(o)}z" style="{st}"/></g>')
x0 = 342; y0 = 84; S3 = 104
g.append('<g class="f">' + f'<path d="M{x0},{y0}h{S3}v{S3}h{-S3}z M{x0},{y0}l{f(S3 * .38)},{f(-S3 * .38)}h{S3}l{f(-S3 * .38)},{f(S3 * .38)}z M{x0 + S3},{y0}l{f(S3 * .38)},{f(-S3 * .38)}v{S3}l{f(-S3 * .38)},{f(S3 * .38)}z" style="fill:var(--sunk);stroke:var(--ink-2);stroke-width:1.2;stroke-linejoin:round"/>'
         + cube(x0 + (S3 - E10[3] * S3) / 2, y0 + (S3 - E10[3] * S3) / 2 + 6, E10[3] * S3, 'p-gold', 'stroke-width:1.6;stroke-linejoin:round') + lab(x0 + S3 / 2 + 18, 3, '3 features') + '</g>')
x0 = 500; y0 = 66
g.append('<g class="f">' + f'<rect x="{x0}" y="{y0}" width="{U_}" height="{U_}" style="fill:var(--sunk);stroke:var(--ink-2);stroke-width:1.4"/>'
         + f'<g class="p-gold"><rect class="pf" x="{f(x0 + U_ / 2 - E10[100] * U_ / 2)}" y="{f(y0 + U_ / 2 - E10[100] * U_ / 2)}" width="{f(E10[100] * U_)}" height="{f(E10[100] * U_)}" style="stroke-width:2"/></g>'
         + text(x0 + U_ / 2, y0 + U_ / 2 + 5, 'nearly all', 'h', 'middle', ' style="font-size:15px"') + lab(x0 + U_ / 2, 100, '100 features') + '</g>')
g.append('</svg>'); out['reach'] = ''.join(g)

json.dump(out, open('fig47.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
print({k: len(v) for k, v in out.items()})
