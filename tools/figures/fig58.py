"""Section 5.8 (anomaly detection): computed figures.
    cd tools/figures && node sim58.js && uv run --with numpy --with scipy --with matplotlib --with scikit-learn==1.6.1 python fig58.py && python3 layout58.py && python3 secmaps.py ch05
Writes fig58.json (one SVG string per figure, plus _num with every number the section quotes).
Main data: the data set of the Python cell at the end of the section (two normal groups of 60 and 52 points, then eight
planted outliers; index 117 is the one in the gap, 118 and 119 sit side by side), so figures, prose and code agree."""
import json, math, os
import numpy as np
from svgkit import f, arrow, text
from fig51 import svg, Map

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, NUM = {}, {}
GAP, PAIR = 117, (118, 119)
def bold(x, y, s, cls='sm', anchor=None): return text(x, y, s, cls, anchor, ' style="font-weight:700"')
def halo(x, y, s, cls='sm', anchor=None, b=False):
    return text(x, y, s, cls, anchor, ' style="paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round' + (';font-weight:700' if b else '') + '"')
def frame(x, y, w, h): return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="8" style="fill:none;stroke:var(--line);stroke-width:1"/>'
def cloud(M, P, r=2.2, op=.55):          # gray points as one round-capped path
    return f'<path d="' + ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in P) + f'" style="stroke:var(--ink-2);stroke-width:{f(2 * r)};stroke-linecap:round;fill:none;opacity:{op}"/>'
def cdots(M, P, cls, r=2.6):             # colored points
    return f'<g class="{cls}"><path class="ps" d="' + ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]))}h0' for p in P) + f'" style="stroke-width:{f(2 * r)};stroke-linecap:round;fill:none"/></g>'
def diamonds(M, P, cls, d=4.6, filled=False):
    o = f'<g class="{cls}"><path class="{"pd" if filled else "ps"}" d="'
    o += ''.join(f'M{f(M.X(p[0]))} {f(M.Y(p[1]) - d)}l{f(d)} {f(d)}l{f(-d)} {f(d)}l{f(-d)} {f(-d)}z' for p in P)
    return o + f'" style="{"" if filled else "fill:var(--surface);"}stroke-width:1.6"/></g>'
def ring(M, p, r, cls, w=1.8, dash=''):
    return f'<g class="{cls}"><circle class="ps" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="{f(r)}" style="fill:none;stroke-width:{w}{";stroke-dasharray:" + dash if dash else ""}"/></g>'
def pill(x, y, w, cls, s):
    return f'<g class="{cls}"><rect class="pf" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="24" rx="12" style="stroke-width:1.4"/>' + text(x + w / 2, y + 16, s, 'sm pt', 'middle', ' style="font-weight:700"') + '</g>'
def dmat(X):
    return np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
def knn(X, k):
    D = dmat(X); np.fill_diagonal(D, np.inf); return np.sort(D, 1)[:, k - 1]
def knn_mean(X, k):
    D = dmat(X); np.fill_diagonal(D, np.inf); return np.sort(D, 1)[:, :k].mean(1)
def zsc(X): return np.abs((X - X.mean(0)) / X.std(0)).max(1)
def rank(s, i): return int(np.sum(s > s[i]) + 1)
def top(s, m): return set(np.argsort(-s)[:m].tolist())

# ------------------------------------------------------------------ the data of the Python cell
rng = np.random.default_rng(0)
NORMAL = np.r_[rng.normal([-2, 0], 0.6, (60, 2)), rng.normal([2.2, 0.4], [0.7, 0.45], (52, 2))]
PLANTED = np.array([[-4.6, 3.1], [4.9, -2.9], [0.3, 3.7], [-0.2, -3.4], [5.1, 2.9], [0.05, 0.3], [-4.6, -2.6], [-4.35, -2.4]])
X = np.r_[NORMAL, PLANTED]; TRUTH = np.r_[np.zeros(112, bool), np.ones(8, bool)]
BOX = [-5.4, 5.9, -4.2, 4.5]
# what the first Python cell prints (thresholds 2.5 and 1.0), so its prose can be checked
def report(s, tau):
    fl = s >= tau; hits = int(np.sum(fl & TRUTH)); return dict(flagged=int(fl.sum()), hits=hits, gap_rank=rank(s, GAP))
NUM['cell'] = dict(z=report(zsc(X), 2.5), k1=report(knn(X, 1), 1.0), k5=report(knn(X, 5), 1.0),
                   k1_pair=[bool(knn(X, 1)[i] < 1.0) for i in PAIR])

# ================================================================== 1. three kinds of anomaly, on a daily signal
def kinds():
    W, H = 640, 190; g = ''
    r = np.random.default_rng(1); t = np.arange(0, 72.01, 0.5)
    y = 20 + 6 * np.sin(2 * np.pi * (t - 9) / 24) + 0.6 * r.normal(size=len(t))
    normal_y = y.copy()
    ip = int(np.argmin(abs(t - 15))); y[ip] += 9                              # point: a spike
    ic_ = int(np.argmin(abs(t - 27))); y[ic_] = 20 + 6 * np.sin(2 * np.pi * (15 - 9) / 24)   # contextual: the midday peak value, at night
    flat = (t >= 54) & (t <= 63); y[flat] = y[int(np.argmax(t >= 54))]                     # collective: the signal stops moving
    lo, hi = float(np.percentile(normal_y, 1)), float(np.percentile(normal_y, 99))
    NUM['kinds'] = dict(ctx=float(y[ic_]), lo=lo, hi=hi, night=float(normal_y[ic_]))
    assert lo < y[ic_] < hi and y[ip] > hi + 3                                 # contextual value is inside the usual range
    M = Map([0, 72, 8, 37], 36, 12, 596, 146, iso=False, pad=4)
    for v in (lo, hi): g += f'<line x1="{f(M.X(0))}" y1="{f(M.Y(v))}" x2="{f(M.X(72))}" y2="{f(M.Y(v))}" style="stroke:var(--ink-2);stroke-width:1;stroke-dasharray:3 4;opacity:.7"/>'
    g += halo(M.X(72), M.Y(hi) - 5, 'usual range', 'sm', 'end')
    g += '<path class="curve" d="M' + ' L'.join(f'{f(M.X(a))},{f(M.Y(b))}' for a, b in zip(t, y)) + '" style="fill:none;stroke-width:2"/>'
    for d in (0, 24, 48, 72): g += text(M.X(d), H - 8, f'day {d // 24 + 1}' if d < 72 else '', 'sm', 'start')
    g += f'<g class="p-rose"><circle class="ps" cx="{f(M.X(t[ip]))}" cy="{f(M.Y(y[ip]))}" r="8" style="fill:none;stroke-width:2.4"/>' + halo(M.X(t[ip]) + 12, M.Y(y[ip]) + 4, 'point', 'sm pt', None, True) + '</g>'
    g += f'<g class="p-gold"><circle class="ps" cx="{f(M.X(t[ic_]))}" cy="{f(M.Y(y[ic_]))}" r="8" style="fill:none;stroke-width:2.4"/>' + halo(M.X(t[ic_]) + 12, M.Y(y[ic_]) - 8, 'contextual (high at night)', 'sm pt', None, True) + '</g>'
    x0, x1 = M.X(54), M.X(63); yy = M.Y(y[flat][0])
    g += f'<g class="p-purple"><rect class="ps" x="{f(x0 - 5)}" y="{f(yy - 10)}" width="{f(x1 - x0 + 10)}" height="20" rx="5" style="fill:none;stroke-width:2.4"/>' + halo((x0 + x1) / 2, yy + 26, 'collective (stuck)', 'sm pt', 'middle', True) + '</g>'
    OUT['kinds'] = svg((W, H - 4), 'Three days of a signal with a daily rhythm and three anomalies. A point anomaly: a single spike far above the usual range. A contextual anomaly: at night the signal shows a value that is normal at midday, inside the usual range but wrong for the time. A collective anomaly: for nine hours the signal stays flat, each value ordinary, the stretch not.', g)

# ================================================================== 2. the base-rate trap: of every 100 alarms, 9 are real
def baserate():
    W, H = 640, 176; g = ''
    n, rate, catch, fa = 1_000_000, .001, .99, .01
    fraud = n * rate; tp = fraud * catch; fp = (n - fraud) * fa; prec = tp / (tp + fp)
    NUM['base'] = dict(n=n, fraud=fraud, tp=tp, fp=fp, alarms=tp + fp, prec=prec)
    k = round(100 * prec)
    s, x0, y0 = 15, 360, 10
    for i in range(100):
        cx, cy = x0 + (i % 10) * (s + 1), y0 + (i // 10) * (s + 1)
        cls, st = ('p-rose', 'pd') if i < k else ('p-slate', 'pf')
        g += f'<g class="{cls}"><rect class="{st}" x="{cx}" y="{cy}" width="{s}" height="{s}" rx="2" style="stroke-width:1"/></g>'
    g += text(x0 + 80, y0 + 10 * (s + 1) + 16, 'of every 100 alarms', 'sm', 'middle')
    rows = [(f'{n:,} payments', ''), (f'{fraud:,.0f} fraud (0.1%)', 'p-rose'), (f'caught: {tp:,.0f} (99%)', 'p-rose'),
            (f'false alarms: {fp:,.0f} (1% of honest)', 'p-slate'), (f'alarms in all: {tp + fp:,.0f}', '')]
    for i, (s_, cls) in enumerate(rows):
        g += (f'<g class="{cls}">' if cls else '') + text(20, 26 + 26 * i, s_, 'sm' + (' pt' if cls else ''), None, ' style="font-weight:700"' if i in (0, 4) else '') + ('</g>' if cls else '')
    g += '<g class="p-slate">' + arrow(300, 90, 344, 90, 'ps', 2, 7) + '</g>'
    g += f'<g class="p-rose">' + text(540, 70, f'{k} real', 'pt h', None) + text(540, 90, 'fraud', 'sm pt') + '</g>'
    g += f'<g class="p-slate">' + text(540, 122, f'{100 - k} false', 'pt h', None) + text(540, 142, 'alarms', 'sm pt') + '</g>'
    OUT['baserate'] = svg((W, H), f'One million payments, of which 1,000 are fraud. A detector catches 99 percent of the fraud ({tp:,.0f}) and raises a false alarm on 1 percent of the honest payments ({fp:,.0f}). Of its {tp + fp:,.0f} alarms, a grid of 100 squares shows that {k} are real fraud and {100 - k} are false alarms.', g)

# ================================================================== 3. masking: the outlier inflates the z-score's own yardstick
def masking():
    W, H = 640, 178; g = ''
    v = np.array([10, 11, 9, 10, 12, 10, 11, 9, 50.])
    mu, sd = v.mean(), v.std(); z50 = (50 - mu) / sd
    med = float(np.median(v)); mad = float(np.median(abs(v - med))); rz = 0.6745 * (50 - med) / mad
    NUM['mask'] = dict(mu=mu, sd=sd, z50=z50, med=med, mad=mad, rz=rz, zmax9=math.sqrt(len(v) - 1))
    M = Map([0, 56, 0, 1], 30, 0, 590, 10, iso=False, pad=0)
    for row, (lab, c, a, b, cls) in enumerate((('mean ± 3 sd', mu, mu - 3 * sd, mu + 3 * sd, 'p-gold'),
                                               ('median ± 3 robust sd', med, med - 3 * mad / .6745, med + 3 * mad / .6745, 'p-teal'))):
        y = 44 + row * 66
        g += bold(30, y - 22, lab, 'sm')
        g += f'<g class="{cls}"><rect class="pf" x="{f(M.X(max(a, 0)))}" y="{y - 12}" width="{f(M.X(min(b, 56)) - M.X(max(a, 0)))}" height="24" rx="5" style="stroke-width:1.2;opacity:.85"/>'
        g += f'<line class="ps" x1="{f(M.X(c))}" y1="{y - 14}" x2="{f(M.X(c))}" y2="{y + 14}" style="stroke-width:2.4"/></g>'
        for x in v:
            cl = 'p-rose' if x == 50 else 'p-slate'
            g += f'<g class="{cl}"><circle class="pd" cx="{f(M.X(x))}" cy="{y}" r="5"/></g>'
        z_ = z50 if row == 0 else rz
        g += f'<g class="{"p-gold" if row == 0 else "p-teal"}">' + halo(M.X(50), y - 18, f'z = {z_:.2f}' if row == 0 else f'robust z = {z_:.0f}', 'sm pt', 'middle', True) + '</g>'
    for x in range(0, 56, 10): g += text(M.X(x), H - 12, str(x), 'sm', 'middle')
    g += f'<line x1="{f(M.X(0))}" y1="{H - 28}" x2="{f(M.X(55))}" y2="{H - 28}" style="stroke:var(--line);stroke-width:1"/>'
    OUT['masking'] = svg((W, H), f'Nine readings: eight between 9 and 12 and one at 50. Top: the band mean plus or minus three standard deviations runs from {mu - 3 * sd:.1f} to {mu + 3 * sd:.1f}, wide enough to contain 50, whose z-score is only {z50:.2f}. Bottom: the band median plus or minus three robust standard deviations is narrow around 10, and 50 has a robust z-score of {rz:.0f}.', g)

# ================================================================== 4. normal points have neighbors (deck 135): two perspectives
def neighbors():
    W, H = 640, 236; g = ''
    k = 5; s = knn(X, k); iN = int(np.argsort(s[:112])[56])           # a typical normal point: median score
    iO = 112                                                           # the planted outlier at (-4.6, 3.1)
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=10, random_state=0).fit(NORMAL); C = km.cluster_centers_
    dc = lambda p: float(np.min(np.linalg.norm(C - p, axis=1)))
    NUM['nb'] = dict(k=k, dN=float(s[iN]), dO=float(s[iO]), cN=dc(X[iN]), cO=dc(X[iO]), ratio=float(s[iO] / s[iN]))
    for idx, (x0, title, cls) in enumerate(((4, f'distance to the {k}th nearest neighbor', 'p-blue'), (326, 'distance to the nearest center', 'p-purple'))):
        g += pill(x0 + 40, 2, 230, cls, title) + frame(x0, 32, 310, 182)
        if idx == 0: g += f'<defs><clipPath id="c5-58-nbclip"><rect x="{f(x0)}" y="32" width="310" height="182" rx="8"/></clipPath></defs>'
        M = Map(BOX, x0 + 2, 34, 306, 178, pad=4)
        g += cloud(M, NORMAL, 2) + diamonds(M, PLANTED, 'p-slate', 3.6)
        for i, c2 in ((iN, 'p-teal'), (iO, 'p-rose')):
            p = X[i]
            if idx == 0:
                g += f'<g clip-path="url(#c5-58-nbclip)">' + ring(M, p, s[i] * M.sx, c2, 1.8, '5 4') + '</g>'
            else:
                c = C[np.argmin(np.linalg.norm(C - p, axis=1))]
                g += f'<g class="{c2}"><line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(c[0]))}" y2="{f(M.Y(c[1]))}" style="stroke-width:2;stroke-dasharray:5 4"/></g>'
            g += f'<g class="{c2}"><circle class="pd" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="4.6"/></g>'
        if idx == 1:
            for c in C: g += f'<g class="p-purple"><path class="ps" d="M{f(M.X(c[0]) - 6)} {f(M.Y(c[1]))}h12M{f(M.X(c[0]))} {f(M.Y(c[1]) - 6)}v12" style="stroke-width:3"/></g>'
        vals = (s[iN], s[iO]) if idx == 0 else (dc(X[iN]), dc(X[iO]))
        g += f'<g class="p-teal">' + halo(x0 + 90, 230, f'normal: {vals[0]:.2f}', 'sm pt', 'middle', True) + '</g>'
        g += f'<g class="p-rose">' + halo(x0 + 220, 230, f'outlier: {vals[1]:.2f}', 'sm pt', 'middle', True) + '</g>'
    OUT['neighbors'] = svg((W, H), f'The same data drawn twice: 112 normal points in two groups and eight planted outliers drawn as diamonds. Left: dashed circles reach the {k}th nearest neighbor of a typical normal point (radius {s[iN]:.2f}) and of an outlier (radius {s[iO]:.2f}). Right: the distance of the same two points to the nearest of two k-means centers, {dc(X[iN]):.2f} and {dc(X[iO]):.2f}.', g)

# ================================================================== 5. three distance scores (deck 136)
def three():
    W, H = 640, 214; g = ''
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=10, random_state=0).fit(X); C = km.cluster_centers_
    S = {'kth': knn(X, 5), 'mean': knn_mean(X, 5), 'cent': np.min(np.linalg.norm(X[:, None] - C[None], axis=2), 1), 'glob': np.linalg.norm(X - X.mean(0), axis=1)}
    hits = {k: len(top(v, 8) & set(range(112, 120))) for k, v in S.items()}
    NUM['three'] = dict(hits=hits, gap={k: rank(v, GAP) for k, v in S.items()}, pair={k: [rank(v, i) for i in PAIR] for k, v in S.items()})
    pw = 208
    for j, (key, title, cls) in enumerate((('kth', '5th-neighbor distance', 'p-blue'), ('cent', 'distance to nearest center', 'p-purple'), ('glob', 'distance to the overall mean', 'p-slate'))):
        x0 = 2 + j * (pw + 8)
        g += pill(x0 + 4, 2, pw - 8, cls, title) + frame(x0, 32, pw, 152)
        M = Map(BOX, x0 + 2, 34, pw - 4, 148, pad=4)
        T = top(S[key], 8)
        g += cloud(M, NORMAL, 1.8, .45) + diamonds(M, PLANTED, 'p-slate', 3.4)
        for i in T: g += ring(M, X[i], 7, 'p-rose', 2)
        if key == 'glob':
            c = X.mean(0); g += f'<g class="p-slate"><path class="ps" d="M{f(M.X(c[0]) - 5)} {f(M.Y(c[1]))}h10M{f(M.X(c[0]))} {f(M.Y(c[1]) - 5)}v10" style="stroke-width:2.6"/></g>'
        if key == 'cent':
            for c in C: g += f'<g class="p-purple"><path class="ps" d="M{f(M.X(c[0]) - 5)} {f(M.Y(c[1]))}h10M{f(M.X(c[0]))} {f(M.Y(c[1]) - 5)}v10" style="stroke-width:2.6"/></g>'
        g += halo(x0 + pw / 2, 202, f'top 8 hold {hits[key]} of the 8 outliers', 'sm', 'middle', True)
    OUT['three'] = svg((W, H - 8), 'Three distance scores on the same data; rings mark the eight highest scores, diamonds the eight planted outliers. ' + '; '.join(f'{t}: the top 8 hold {hits[k]} of the 8 outliers' for k, t in (('kth', 'distance to the 5th neighbor'), ('cent', 'distance to the nearest of two k-means centers'), ('glob', 'distance to the overall mean'))) + f'; the outlier in the gap ranks {rank(S["glob"], GAP)} of 120 by distance to the overall mean' + '.', g)

# ================================================================== 6. worked example (deck 137): points near (0, 0), one at (10, 10)
def example():
    P = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [10, 10.]]); k = 2
    D = dmat(P); np.fill_diagonal(D, np.inf); far = np.sort(D[4])
    s = np.sort(D, 1)[:, k - 1]; med = float(np.median(s)); cen = P.mean(0)
    NUM['ex'] = dict(k=k, d_far=[float(v) for v in far[:4]], s=[float(v) for v in s], med=med, thr=3 * med,
                     flag=[bool(v > 3 * med) for v in s], cen=[float(c) for c in cen],
                     dcen=[float(np.linalg.norm(p - cen)) for p in P], dcen4=float(np.linalg.norm(P[:4] - P[:4].mean(0), axis=1).max()),
                     far_to_c4=float(np.linalg.norm(P[4] - P[:4].mean(0))))
    assert s[:4].tolist() == [1, 1, 1, 1] and NUM['ex']['flag'] == [False] * 4 + [True]

# ================================================================== 7. choosing k: two outliers side by side vouch for each other
def choosek():
    W, H = 640, 204; g = ''
    S1, S5 = knn(X, 1), knn(X, 5)
    NUM['k'] = dict(pair1=[float(S1[i]) for i in PAIR], pair5=[float(S5[i]) for i in PAIR], max1=float(S1[:112].max()), max5=float(S5[:112].max()),
                    r1=[rank(S1, i) for i in PAIR], r5=[rank(S5, i) for i in PAIR], gap1=float(S1[GAP]), hits1=len(top(S1, 8) & set(range(112, 120))), hits5=len(top(S5, 8) & set(range(112, 120))))
    pw = 312
    for j, (S, kk, cls) in enumerate(((S1, 1, 'p-gold'), (S5, 5, 'p-blue'))):
        x0 = 4 + j * (pw + 8)
        g += pill(x0 + 70, 2, pw - 140, cls, f'k = {kk}') + frame(x0, 32, pw, 150)
        M = Map(BOX, x0 + 2, 34, pw - 4, 146, pad=4)
        g += cloud(M, NORMAL, 1.8, .45) + diamonds(M, PLANTED, 'p-slate', 3.4)
        for i in top(S, 8): g += ring(M, X[i], 7, 'p-rose', 2)
        for i in PAIR: g += ring(M, X[i], S[i] * M.sx, cls, 1.4, '4 3') if S[i] * M.sx > 3 else ''
        g += halo(x0 + pw / 2, 198, f'the pair: ranks {rank(S, PAIR[0])} and {rank(S, PAIR[1])} of 120; top 8 hold {len(top(S, 8) & set(range(112, 120)))} outliers', 'sm', 'middle', True)
    OUT['choosek'] = svg((W, H), f'The same data scored with k = 1 and k = 5; rings mark the eight highest scores. Two outliers in the lower left sit next to each other. With k = 1 each one\'s nearest neighbor is the other, at {S1[PAIR[0]]:.2f}, so they rank {rank(S1, PAIR[0])} and {rank(S1, PAIR[1])}. With k = 5 their fifth neighbors are far away and they rank {rank(S5, PAIR[0])} and {rank(S5, PAIR[1])}.', g)

# ================================================================== 8. scaling: a distance in pascals drowns a distance in degrees
def scaling():
    W, H = 640, 222; g = ''
    r = np.random.default_rng(3); n = 60
    T = r.normal(60, 2, n); Pp = r.normal(101_300, 400, n)
    T[-1], Pp[-1] = 71.0, 101_350.0                              # the faulty machine: hot, normal pressure
    A = np.c_[T, Pp]; Z = (A - A.mean(0)) / A.std(0)
    s_raw, s_std = knn(A, 5), knn(Z, 5)
    NUM['scale'] = dict(n=n, T=71.0, zT=float(Z[-1, 0]), zP=float(Z[-1, 1]), rank_raw=rank(s_raw, n - 1), rank_std=rank(s_std, n - 1),
                        sdT=float(A[:-1, 0].std()), sdP=float(A[:-1, 1].std()))
    assert rank(s_std, n - 1) == 1 and rank(s_raw, n - 1) > 10
    pw = 312
    for j, (s, title, cls) in enumerate(((s_raw, 'raw units (°C and Pa)', 'p-gold'), (s_std, 'standardized', 'p-teal'))):
        x0 = 4 + j * (pw + 8)
        g += pill(x0 + 50, 2, pw - 100, cls, title) + frame(x0, 32, pw, 160)
        M = Map([A[:, 0].min() - 1, A[:, 0].max() + 1, A[:, 1].min() - 150, A[:, 1].max() + 150], x0 + 36, 36, pw - 44, 140, iso=False, pad=2)
        g += cloud(M, A[:-1], 2.2, .5)
        for i in top(s, 3): g += ring(M, A[i], 7, 'p-rose', 2)
        g += f'<g class="p-rose"><circle class="pd" cx="{f(M.X(A[-1, 0]))}" cy="{f(M.Y(A[-1, 1]))}" r="4"/></g>'
        g += text(x0 + pw / 2, 190, 'temperature', 'sm', 'middle') + text(x0 + 12, 106, 'pressure', 'sm', 'middle', f' transform="rotate(-90 {x0 + 12} 106)"')
        g += halo(x0 + pw / 2, 214, f'hot machine ranked {rank(s, n - 1)} of {n}', 'sm', 'middle', True)
    OUT['scaling'] = svg((W, H), f'{n} machines, temperature in degrees Celsius against pressure in pascals, scored by the distance to the 5th neighbor; rings mark the three highest scores. One machine runs at 71 degrees, {Z[-1, 0]:.1f} standard deviations hotter than the rest, at a normal pressure. In raw units a pressure difference of a few hundred pascals outweighs any temperature difference and the hot machine ranks {rank(s_raw, n - 1)}; after standardizing it ranks 1.', g)

# ================================================================== 9. many features: irrelevant ones bury the outliers
def dims():
    W, H = 640, 200; g = ''
    ds = [0, 2, 5, 10, 20, 50, 100, 200]; rec = []
    for d in ds:
        hs = []
        for seed in range(5):
            r = np.random.default_rng(100 + seed)
            XX = np.c_[X, r.normal(0, 1, (len(X), d))] if d else X
            hs.append(len(top(knn(XX, 5), 8) & set(range(112, 120))))
        rec.append(float(np.mean(hs)))
    NUM['dims'] = dict(ds=ds, hits=rec)
    assert rec[0] == 8 and rec[-1] < 4
    M = Map([0, len(ds) - 1, 0, 8], 60, 14, 560, 140, iso=False, pad=4)
    for v in (0, 4, 8): g += f'<line x1="{f(M.X(0))}" y1="{f(M.Y(v))}" x2="{f(M.X(len(ds) - 1))}" y2="{f(M.Y(v))}" style="stroke:var(--line);stroke-width:.8"/>' + text(M.X(0) - 8, M.Y(v) + 4, str(v), 'sm', 'end')
    for i, d in enumerate(ds): g += text(M.X(i), M.Y(0) + 18, str(d), 'sm', 'middle')
    g += text(M.X(len(ds) - 1), M.Y(0) + 36, 'irrelevant features added to the 2 real ones', 'sm', 'end')
    g += text(16, M.Y(4), 'outliers in top 8', 'sm', 'middle', f' transform="rotate(-90 16 {f(M.Y(4))})"')
    g += '<g class="p-blue"><path class="ps" d="M' + ' L'.join(f'{f(M.X(i))},{f(M.Y(v))}' for i, v in enumerate(rec)) + '" style="fill:none;stroke-width:2.6"/>'
    g += ''.join(f'<circle class="pd" cx="{f(M.X(i))}" cy="{f(M.Y(v))}" r="4"/>' for i, v in enumerate(rec)) + '</g>'
    OUT['dims'] = svg((W, H), 'The number of planted outliers among the eight highest 5th-neighbor distances, averaged over five runs, as irrelevant random features are added to the two real ones: ' + ', '.join(f'{d} features: {v:g}' for d, v in zip(ds, rec)) + '.', g)

# ================================================================== 10. local outlier factor: P and T
def lof():
    W, H = 640, 236; g = ''
    from sklearn.neighbors import LocalOutlierFactor
    r = np.random.default_rng(7)
    tight = r.normal([0, 0], 0.18, (40, 2)); loose = r.normal([4.2, 0.2], 0.62, (25, 2))
    best = None
    for px in np.linspace(0.5, 1.2, 15):                    # P: just outside the tight group
        Pp = np.array([[px, 0.35]]); XX = np.r_[tight, loose, Pp]
        lo = LocalOutlierFactor(n_neighbors=5).fit(XX); lofs = -lo.negative_outlier_factor_; s5 = knn(XX, 5)
        j = 40 + int(np.argmin(abs(s5[40:65] - s5[-1])))   # T: the loose-group point with the closest 5th-neighbor distance
        if abs(s5[j] - s5[-1]) < .05 * s5[-1] and lofs[-1] > 4: best = (XX, lofs, s5, j); break
    assert best is not None
    XX, lofs, s5, j = best; iP = len(XX) - 1
    NUM['lof'] = dict(dP=float(s5[iP]), dT=float(s5[j]), lofP=float(lofs[iP]), lofT=float(lofs[j]), others_max=float(np.max(np.delete(lofs, iP))),
                      loose_more=int(np.sum(s5[40:65] > s5[iP])), n_loose=25)
    M = Map([-0.8, 6.2, -1.6, 1.9], 10, 6, 620, 196, pad=4)
    g += cloud(M, XX[:-1], 2.4, .55)
    for i, cls, lab in ((iP, 'p-rose', 'P'), (j, 'p-blue', 'T')):
        g += ring(M, XX[i], s5[i] * M.sx, cls, 1.8, '5 4') + f'<g class="{cls}"><circle class="pd" cx="{f(M.X(XX[i, 0]))}" cy="{f(M.Y(XX[i, 1]))}" r="5"/>' + halo(M.X(XX[i, 0]) + 8, M.Y(XX[i, 1]) - 8, lab, 'pt h', None, True) + '</g>'
    g += text(M.X(0), M.Y(-0.9), 'tight group', 'sm', 'middle') + text(M.X(4.2), M.Y(-1.45), 'loose group', 'sm', 'middle')
    g += f'<g class="p-rose">' + halo(160, 228, f'P: 5th neighbor at {s5[iP]:.2f}, LOF {lofs[iP]:.1f}', 'sm pt', 'middle', True) + '</g>'
    g += f'<g class="p-blue">' + halo(470, 228, f'T: 5th neighbor at {s5[j]:.2f}, LOF {lofs[j]:.1f}', 'sm pt', 'middle', True) + '</g>'
    OUT['lof'] = svg((W, H), f'A tight group on the left, a loose group on the right, and a point P just outside the tight group. Dashed circles reach the fifth nearest neighbor. P and a typical point T of the loose group have their fifth neighbors at almost the same distance, {s5[iP]:.2f} and {s5[j]:.2f}, but the local outlier factor is {lofs[iP]:.1f} for P and {lofs[j]:.1f} for T.', g)

# ================================================================== 11. isolation forest: few splits for an outlier, many for a normal point
def iso_splits(P, i, r):
    idx = np.arange(len(P)); box = [[P[:, 0].min(), P[:, 0].max()], [P[:, 1].min(), P[:, 1].max()]]; out = []
    while len(idx) > 1 and len(out) < 200:
        f0 = int(r.integers(2)); done = True
        for t in range(2):
            fe = (f0 + t) % 2; lo, hi = P[idx, fe].min(), P[idx, fe].max()
            if hi <= lo: continue
            s = lo + r.random() * (hi - lo); low = P[i, fe] < s; nxt = idx[(P[idx, fe] < s) == low]
            if len(nxt) == len(idx): continue
            out.append((fe, s, [b[:] for b in box])); box[fe][1 if low else 0] = s; idx = nxt; done = False; break
        if done: break
    return out, box
def cfac(n): return 0 if n <= 1 else 1 if n == 2 else 2 * (math.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
def iforest():
    W, H = 640, 228; g = ''
    iO = 113                                     # the outlier at (4.9, -2.9)
    iN = int(np.argmin(np.linalg.norm(X[:112] - NORMAL[:60].mean(0), axis=1)))   # the point nearest the middle of the left group
    avg = lambda i: float(np.mean([len(iso_splits(X, i, np.random.default_rng(s))[0]) for s in range(200)]))
    NUM['iso'] = dict(avgO=avg(iO), avgN=avg(iN))
    for j, (i, seed, title, cls) in enumerate(((iO, 3, 'an outlier', 'p-rose'), (iN, 3, 'a normal point', 'p-teal'))):
        sp, bx = iso_splits(X, i, np.random.default_rng(seed))
        NUM['iso']['n' + 'ON'[j]] = len(sp)
        x0 = 4 + j * 320
        M = Map(BOX, x0 + 2, 34, 308, 160, pad=4)
        g += pill(x0 + 60, 2, 192, cls, f'{title}: {len(sp)} splits') + frame(x0, 32, 312, 164)
        g += cloud(M, X, 1.8, .45)
        for k, (fe, s, b) in enumerate(sp):
            if fe == 0: x = M.X(s); d = f'M{f(x)} {f(M.Y(b[1][1]))}V{f(M.Y(b[1][0]))}'
            else: y = M.Y(s); d = f'M{f(M.X(b[0][0]))} {f(y)}H{f(M.X(b[0][1]))}'
            g += f'<g class="p-blue"><path class="ps" d="{d}" style="stroke-width:1.3;opacity:{.95 if k < 12 else .5}"/></g>'
        g += f'<g class="{cls}"><rect class="ps" x="{f(M.X(bx[0][0]))}" y="{f(M.Y(bx[1][1]))}" width="{f(M.X(bx[0][1]) - M.X(bx[0][0]))}" height="{f(M.Y(bx[1][0]) - M.Y(bx[1][1]))}" style="fill:none;stroke-width:2"/>'
        g += f'<circle class="pd" cx="{f(M.X(X[i, 0]))}" cy="{f(M.Y(X[i, 1]))}" r="5"/></g>'
        g += halo(x0 + 156, 216, f'average over 200 random trees: {NUM["iso"]["avg" + "ON"[j]]:.1f} splits', 'sm', 'middle', True)
    OUT['iforest'] = svg((W, H), f'One random tree each. Left: random vertical and horizontal cuts isolate the outlier at the lower right after {NUM["iso"]["nO"]} splits. Right: a point in the middle of the left group needs {NUM["iso"]["nN"]} splits. Averaged over 200 random trees: {NUM["iso"]["avgO"]:.1f} and {NUM["iso"]["avgN"]:.1f} splits.', g)

def iscore():
    W, H = 640, 150; g = ''
    c = cfac(256); NUM['iscore'] = dict(c=c, s4=2 ** (-4 / c), s12=2 ** (-12 / c), shalf=c)
    M = Map([0, 22, 0, 1], 60, 6, 560, 110, iso=False, pad=4)
    for v in (0, .5, 1): g += f'<line x1="{f(M.X(0))}" y1="{f(M.Y(v))}" x2="{f(M.X(22))}" y2="{f(M.Y(v))}" style="stroke:var(--line);stroke-width:.8"/>' + text(M.X(0) - 8, M.Y(v) + 4, f'{v:g}', 'sm', 'end')
    for h in range(0, 23, 4): g += text(M.X(h), M.Y(0) + 18, str(h), 'sm', 'middle')
    g += text(M.X(22), M.Y(0) + 34, 'average path length E[h(x)]', 'sm', 'end') + text(20, M.Y(.5), 's(x)', 'sm', 'middle')
    hs = np.linspace(0, 22, 120)
    g += '<g class="p-blue"><path class="ps" d="M' + ' L'.join(f'{f(M.X(h))},{f(M.Y(2 ** (-h / c)))}' for h in hs) + '" style="fill:none;stroke-width:2.6"/></g>'
    for h, cls, lab, dx, dy, anc in ((4, 'p-rose', f'4 splits: {2 ** (-4 / c):.2f}', 8, -8, None), (c, 'p-slate', f'{c:.2f} splits (= c): 0.5', -8, 18, 'end'),
                                     (12, 'p-teal', f'12 splits: {2 ** (-12 / c):.2f}', 8, -10, None)):
        v = 2 ** (-h / c)
        g += f'<g class="{cls}"><circle class="pd" cx="{f(M.X(h))}" cy="{f(M.Y(v))}" r="4.5"/>' + halo(M.X(h) + dx, M.Y(v) + dy, lab, 'sm pt', anc, True) + '</g>'
    OUT['iscore'] = svg((W, H), f'The isolation-forest score s = 2 to the power of minus the average path length divided by c(n), for n = 256, where c = {c:.2f}. A point isolated after 4 splits on average scores {2 ** (-4 / c):.2f}; at {c:.2f} splits the score is 0.5; after 12 splits it is {2 ** (-12 / c):.2f}.', g)

# ================================================================== 12. one-class SVM: a boundary around normal data, two settings
def contour_paths(xx, yy, Z, level, M):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cs = plt.contour(xx, yy, Z, levels=[level]); d = ''
    for seg in cs.allsegs[0]:
        if len(seg) > 2: d += 'M' + ' L'.join(f'{f(M.X(a))},{f(M.Y(b))}' for a, b in seg[::2]) + 'Z'
    plt.close('all'); return d
def ocsvm():
    W, H = 640, 222; g = ''
    from sklearn.svm import OneClassSVM
    xx, yy = np.meshgrid(np.linspace(BOX[0], BOX[1], 220), np.linspace(BOX[2], BOX[3], 180))
    NUM['svm'] = dict(nu=.05, runs=[])
    pw = 208
    for j, (gam, cls) in enumerate(((.1, 'p-gold'), (.3, 'p-teal'), (2.0, 'p-purple'))):
        m = OneClassSVM(kernel='rbf', nu=.05, gamma=gam).fit(NORMAL)
        out_tr = int(np.sum(m.predict(NORMAL) == -1)); caught = int(np.sum(m.predict(PLANTED) == -1)); gap_out = bool(m.predict(PLANTED[5:6])[0] == -1)
        NUM['svm']['runs'].append(dict(gamma=gam, out_train=out_tr, caught=caught, gap=gap_out))
        x0 = 2 + j * (pw + 8)
        M = Map(BOX, x0 + 2, 34, pw - 4, 146, pad=4)
        g += pill(x0 + 34, 2, pw - 68, cls, f'gamma = {gam:g}') + frame(x0, 32, pw, 150)
        Z = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        g += f'<g class="{cls}"><path class="pf" d="{contour_paths(xx, yy, Z, 0, M)}" style="stroke-width:2;fill-rule:evenodd"/></g>'
        g += cloud(M, NORMAL, 1.8, .5) + diamonds(M, PLANTED, 'p-rose', 3.6)
        g += halo(x0 + pw / 2, 200, f'outliers outside: {caught} of 8', 'sm', 'middle', True) + halo(x0 + pw / 2, 216, f'normal outside: {out_tr} of 112', 'sm', 'middle', True)
    r0, rm, r1 = NUM['svm']['runs']
    OUT['ocsvm'] = svg((W, H), f'A one-class support vector machine trained on the 112 normal points only, with nu = 0.05, drawn with three kernel widths. The shaded region is what the model calls normal; diamonds are the eight outliers. With gamma = 0.1 the boundary is one smooth blob: {r0["caught"]} of 8 outliers fall outside, and {r0["out_train"]} normal points. With gamma = 0.3 it wraps both groups: {rm["caught"]} of 8 outside, and {rm["out_train"]} normal points. With gamma = 2 it hugs the points too tightly: {r1["caught"]} of 8 outside, but also {r1["out_train"]} normal points.', g)

# ================================================================== 13. reconstruction error with PCA: breaking the pattern
def recon():
    W, H = 640, 226; g = ''
    r = np.random.default_rng(11); n = 80
    a = r.normal(50, 6, n); b = a + r.normal(0, 1.2, n)          # two sensors on the same machine: they move together
    A = np.c_[a, b]; mu = A.mean(0); U = np.linalg.svd(A - mu, full_matrices=False)[2][0]
    rec = lambda p: mu + ((p - mu) @ U) * U
    err = lambda p: float(np.sum((p - rec(p)) ** 2))
    pA = np.array([58.0, 44.0])                                  # each value ordinary, the pair is not
    pB = np.array([68.0, 68.5])                                  # extreme values, the usual relationship
    lo, hi = A.min(0), A.max(0)
    errs = np.array([err(p) for p in A])
    NUM['recon'] = dict(eA=err(pA), eB=err(pB), emax=float(errs.max()), inA=bool(np.all((pA > lo) & (pA < hi))), zB=float(((pB - A.mean(0)) / A.std(0)).max()), zA=float(np.abs((pA - A.mean(0)) / A.std(0)).max()),
                        p56=json.load(open(os.path.join(HERE, 'fig56.json')))['_num']['project']['err2'])
    assert NUM['recon']['inA'] and err(pA) > 10 * errs.max() and err(pB) < errs.max()
    M = Map([28, 74, 28, 74], 150, 8, 340, 196, pad=4)
    g += f'<line x1="{f(M.X(28))}" y1="{f(M.Y(28))}" x2="{f(M.X(74))}" y2="{f(M.Y(28))}" style="stroke:var(--line)"/><line x1="{f(M.X(28))}" y1="{f(M.Y(28))}" x2="{f(M.X(28))}" y2="{f(M.Y(74))}" style="stroke:var(--line)"/>'
    t0, t1 = (np.array([30, 30]) - mu) @ U, (np.array([72, 72]) - mu) @ U
    p0, p1 = mu + t0 * U, mu + t1 * U
    g += f'<g class="p-blue"><line class="ps" x1="{f(M.X(p0[0]))}" y1="{f(M.Y(p0[1]))}" x2="{f(M.X(p1[0]))}" y2="{f(M.Y(p1[1]))}" style="stroke-width:2.2"/></g>'
    g += cloud(M, A, 2.2, .5)
    for p, cls, lab in ((pA, 'p-rose', 'A'), (pB, 'p-teal', 'B')):
        q = rec(p)
        g += f'<g class="{cls}"><line class="ps" x1="{f(M.X(p[0]))}" y1="{f(M.Y(p[1]))}" x2="{f(M.X(q[0]))}" y2="{f(M.Y(q[1]))}" style="stroke-width:2;stroke-dasharray:4 3"/>'
        g += f'<circle class="pd" cx="{f(M.X(p[0]))}" cy="{f(M.Y(p[1]))}" r="5"/>' + halo(M.X(p[0]) + 8, M.Y(p[1]) + 14, lab, 'pt h', None, True) + '</g>'
    g += text(M.X(51), M.Y(28) + 18, 'sensor 1', 'sm', 'middle') + text(M.X(28) - 12, M.Y(51), 'sensor 2', 'sm', 'middle', f' transform="rotate(-90 {f(M.X(28) - 12)} {f(M.Y(51))})"')
    g += f'<g class="p-blue">' + text(510, 40, 'PCA line (1 component)', 'sm pt', 'middle', ' style="font-weight:700"') + '</g>'
    g += f'<g class="p-rose">' + text(510, 92, f'A: error {err(pA):.0f}', 'pt h', 'middle') + text(510, 110, 'each value ordinary,', 'sm', 'middle') + text(510, 126, 'the pair is not', 'sm', 'middle') + '</g>'
    g += f'<g class="p-teal">' + text(510, 162, f'B: error {err(pB):.2f}', 'pt h', 'middle') + text(510, 180, 'extreme values,', 'sm', 'middle') + text(510, 196, 'usual relationship', 'sm', 'middle') + '</g>'
    OUT['recon'] = svg((W, H), f'Two sensors that move together, 80 normal readings and the line of the first principal component. Point A has each value within the normal range but breaks the relationship; its squared reconstruction error is {err(pA):.0f}, against at most {errs.max():.1f} for the normal readings. Point B has extreme values that keep the relationship; its error is only {err(pB):.2f}.', g)

# ================================================================== 14. six ways to turn "different" into a number (deck 142)
def families():
    W, H = 640, 168; g = ''
    r = np.random.default_rng(21); Q = r.normal(0, 1, (34, 2)) * [1.0, 0.55]; Q = Q @ np.array([[.87, .5], [-.5, .87]]); o = np.array([2.3, -1.9])
    PP = np.r_[Q, [o]]
    from sklearn.svm import OneClassSVM
    pw, gap = 100, 8
    titles = [('Statistical', 'far from the mean', 'p-slate'), ('Distance', 'far from neighbors', 'p-blue'), ('Density', 'sparser than', 'p-teal'),
              ('Isolation', 'quick to cut off', 'p-gold'), ('Boundary', 'outside a learned', 'p-purple'), ('Reconstruction', 'rebuilt badly', 'p-orange')]
    sub2 = ['', '', 'its neighbors', '', 'boundary', '']
    bx = [-3.2, 3.4, -3.2, 3.2]
    for j, (t1, t2, cls) in enumerate(titles):
        x0 = 4 + j * (pw + gap)
        g += frame(x0, 4, pw, pw)
        M = Map(bx, x0 + 2, 6, pw - 4, pw - 4, pad=3)
        if j == 0:
            mu, sd = PP.mean(0), PP.std(0)
            g += f'<g class="{cls}"><rect class="pf" x="{f(M.X(mu[0] - 2 * sd[0]))}" y="{f(M.Y(mu[1] + 2 * sd[1]))}" width="{f(4 * sd[0] * M.sx)}" height="{f(4 * sd[1] * M.sy)}" style="stroke-width:1.2"/></g>'
        if j == 1: g += ring(M, o, knn(PP, 3)[-1] * M.sx, cls, 1.6, '4 3')
        if j == 2:
            g += ring(M, o, knn(PP, 3)[-1] * M.sx, cls, 1.4, '4 3')
            nb = np.argsort(np.linalg.norm(Q - o, axis=1))[0]; g += ring(M, Q[nb], knn(PP, 3)[nb] * M.sx, cls, 1.4)
        if j == 3:
            sp, b = iso_splits(PP, len(PP) - 1, np.random.default_rng(2))
            for fe, s, bb in sp:
                d = f'M{f(M.X(s))} {f(M.Y(bb[1][1]))}V{f(M.Y(bb[1][0]))}' if fe == 0 else f'M{f(M.X(bb[0][0]))} {f(M.Y(s))}H{f(M.X(bb[0][1]))}'
                g += f'<g class="{cls}"><path class="ps" d="{d}" style="stroke-width:1.4"/></g>'
        if j == 4:
            xx, yy = np.meshgrid(np.linspace(bx[0], bx[1], 120), np.linspace(bx[2], bx[3], 120))
            m = OneClassSVM(nu=.05, gamma=.3).fit(Q); Z = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            g += f'<g class="{cls}"><path class="pf" d="{contour_paths(xx, yy, Z, 0, M)}" style="stroke-width:1.4"/></g>'
        if j == 5:
            mu = Q.mean(0); U = np.linalg.svd(Q - mu)[2][0]; q = mu + ((o - mu) @ U) * U
            a_, b_ = mu - 3.4 * U, mu + 3.4 * U
            g += f'<g class="{cls}"><line class="ps" x1="{f(M.X(a_[0]))}" y1="{f(M.Y(a_[1]))}" x2="{f(M.X(b_[0]))}" y2="{f(M.Y(b_[1]))}" style="stroke-width:1.8"/><line class="ps" x1="{f(M.X(o[0]))}" y1="{f(M.Y(o[1]))}" x2="{f(M.X(q[0]))}" y2="{f(M.Y(q[1]))}" style="stroke-width:1.6;stroke-dasharray:3 2"/></g>'
        g += cloud(M, Q, 1.5, .55) + f'<g class="p-rose"><circle class="pd" cx="{f(M.X(o[0]))}" cy="{f(M.Y(o[1]))}" r="3.6"/></g>'
        g += f'<g class="{cls}">' + text(x0 + pw / 2, pw + 22, t1, 'sm pt', 'middle', ' style="font-weight:700"') + '</g>'
        g += text(x0 + pw / 2, pw + 38, t2, 'sm', 'middle') + (text(x0 + pw / 2, pw + 52, sub2[j], 'sm', 'middle') if sub2[j] else '')
    OUT['families'] = svg((W, H), 'Six small panels with the same data, one group of points and one outlier in red, each showing how one family of detectors sees the outlier: statistical, outside a box of two standard deviations around the mean; distance, a large circle to its third neighbor; density, a larger circle than its neighbor needs; isolation, cut off by a few random splits; boundary, outside a learned region; reconstruction, far from the PCA line.', g)

# ================================================================== 15. precision and recall as the threshold moves
def evalfig():
    W, H = 640, 190; g = ''
    s = knn(X, 5); ts = np.linspace(0.2, 2.6, 241)
    P, R = [], []
    for t in ts:
        fl = s >= t; tp = np.sum(fl & TRUTH); P.append(tp / fl.sum() if fl.sum() else np.nan); R.append(tp / 8)
    P, R = np.array(P), np.array(R)
    at = lambda t: (float(P[np.argmin(abs(ts - t))]), float(R[np.argmin(abs(ts - t))]), int(np.sum(s >= t)))
    NUM['eval'] = dict(t1=at(1.0), t05=at(0.5), t2=at(2.0))
    M = Map([0.2, 2.6, 0, 1], 60, 10, 500, 140, iso=False, pad=4)
    for v in (0, .5, 1): g += f'<line x1="{f(M.X(.2))}" y1="{f(M.Y(v))}" x2="{f(M.X(2.6))}" y2="{f(M.Y(v))}" style="stroke:var(--line);stroke-width:.8"/>' + text(M.X(.2) - 8, M.Y(v) + 4, f'{v:g}', 'sm', 'end')
    for t in (0.5, 1, 1.5, 2, 2.5): g += text(M.X(t), M.Y(0) + 18, f'{t:g}', 'sm', 'middle')
    g += text(M.X(2.6), M.Y(0) + 34, 'threshold τ on the 5th-neighbor distance', 'sm', 'end')
    for arr, cls, lab, (xl, yl) in ((P, 'p-blue', 'precision', (M.X(.62), M.Y(.16))), (R, 'p-rose', 'recall', (578, M.Y(.9) + 4))):
        pts = [(t, v) for t, v in zip(ts, arr) if not np.isnan(v)]
        g += f'<g class="{cls}"><path class="ps" d="M' + ' L'.join(f'{f(M.X(t))},{f(M.Y(v))}' for t, v in pts) + '" style="fill:none;stroke-width:2.4"/>' + text(xl, yl, lab, 'sm pt', None, ' style="font-weight:700"') + '</g>'
    g += f'<line x1="{f(M.X(1))}" y1="{f(M.Y(1.04))}" x2="{f(M.X(1))}" y2="{f(M.Y(0))}" style="stroke:var(--ink);stroke-width:1.2;stroke-dasharray:4 3"/>'
    OUT['eval'] = svg((W, H - 5), 'Precision and recall of the 5th-neighbor distance on the section\'s data as the threshold moves from 0.2 to 2.6. Lowering the threshold flags more points: recall rises to 1 while precision falls. ' + ', '.join(f'At {t}: precision {v[0]:.2f}, recall {v[1]:.2f}, {v[2]} flagged' for t, v in (('0.5', NUM['eval']['t05']), ('1.0', NUM['eval']['t1']), ('2.0', NUM['eval']['t2']))) + '.', g)

for fn in (kinds, baserate, masking, neighbors, three, example, choosek, scaling, dims, lof, iforest, iscore, ocsvm, recon, families, evalfig): fn()

# ------------------------------------------------------------------ checks on what the prose says
c = NUM['cell']; assert c['z']['gap_rank'] == 120 and c['k1_pair'] == [True, True] and c['k5']['hits'] == 8
assert NUM['three']['hits']['kth'] == 8 and NUM['three']['hits']['cent'] == 8 and NUM['three']['hits']['glob'] < 8 and NUM['three']['gap']['glob'] == 120 and set(NUM['three']['hits'].values()) <= {6, 7, 8}
assert NUM['k']['r1'][0] > 8 and NUM['k']['r1'][1] > 8 and max(NUM['k']['r5']) <= 8
assert NUM['iso']['nO'] < NUM['iso']['nN'] and NUM['iso']['avgO'] < NUM['iso']['avgN'] / 2
assert NUM['lof']['lofP'] > 3 * NUM['lof']['lofT']
r0, rm, r1 = NUM['svm']['runs']; assert r0['caught'] < 8 and not r0['gap'] and rm['caught'] == 8 and rm['out_train'] <= 6 and r1['out_train'] > 3 * rm['out_train']
assert NUM['eval']['t1'][0] == 1 and NUM['eval']['t1'][1] == 1
json.dump({**OUT, '_num': NUM}, open(os.path.join(HERE, 'fig58.json'), 'w'), indent=0, default=float)
print(json.dumps(NUM, indent=1, default=float))
for kk, vv in OUT.items(): print(f'{kk:12s} {len(vv):7d} chars')
