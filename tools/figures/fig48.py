"""Section 4.8 figures (Chapter 1 layout). The pictures come from the Supervised Machine Learning deck, slides 108-123
(decision trees), recreated with the section's own data:
  golf      a table of fourteen days turned into a tree of questions (slide 108; data: Quinlan 1986, Table 1)
  parts     root, decision nodes, branches, leaves, depth, pruning (slides 112, 113)
  boxes     each split cuts a box in two; every leaf owns a box (slides 109, 119)
  entropy   entropy against the fraction of one class, with groups of eight drawn on the curve (slides 114, 115)
  gini      Gini impurity as the chance that two random draws disagree (slide 116)
  split     the ten applicants split by balance and by residence (slides 120-122, with the section's own data)
  scan      points for the c4dtscan animation: try every threshold of both features, keep the best, recurse (slide 118)
  regr      regression trees of depth 1, 2 and 5: staircases (slide 117)
  unstable  two bootstrap samples of the same data, two different trees (slide 123)
Every number is computed here.
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig48.py
Writes fig48.json and prints the numbers quoted in the section text."""
import json, math
import numpy as np
from svgkit import f, arrow, text
out, nums = {}, {}
CY, CN = 'p-blue', 'p-rose'                 # yes / repaid / class 0 (blue)  and  no / default / class 1 (rose)
HALO = 'paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round'

def path(pts): return ''.join(('L' if i else 'M') + f'{f(a)},{f(b)}' for i, (a, b) in enumerate(pts))
def star(x, y, r=7):
    p = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5; rr = r if i % 2 == 0 else r * 0.45
        p.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    return f'<path class="pd" d="{path(p)}z" style="stroke:var(--surface);stroke-width:1"/>'
def mark(x, y, yes, r=6):
    """yes = blue dot, no = rose star"""
    if yes: return f'<g class="{CY}"><circle class="pd" cx="{f(x)}" cy="{f(y)}" r="{f(r * 0.78)}" style="stroke:var(--surface);stroke-width:1.2"/></g>'
    return f'<g class="{CN}">{star(x, y, r * 1.12)}</g>'
def box(x, y, w, h, col, label, fs=13, rx=7, extra='', bold=True):
    return (f'<g class="{col}"><rect class="pf" x="{f(x - w / 2)}" y="{f(y - h / 2)}" width="{f(w)}" height="{f(h)}" rx="{rx}" style="stroke-width:1.6{extra}"/>'
            f'<text class="pt{" h" if bold else ""}" x="{f(x)}" y="{f(y + fs * 0.36)}" text-anchor="middle" style="font-size:{fs}px">{label}</text></g>')
def edge(x1, y1, x2, y2, lab=None, side=0, dash=False):
    d = ';stroke-dasharray:5 4' if dash else ''
    s = f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" style="stroke:var(--ink-2);stroke-width:1.5{d}"/>'
    if lab: s += text((x1 + x2) / 2 + side, (y1 + y2) / 2 + 4, lab, 'sm', 'middle', f' style="{HALO}"')
    return s
def legend(x, y, yes='yes', no='no'):
    return mark(x, y, 1) + text(x + 10, y + 4, yes, 'sm', 'start') + mark(x + 22 + 7 * len(yes), y, 0) + text(x + 32 + 7 * len(yes), y + 4, no, 'sm', 'start')
def H(p):
    p = np.asarray(p, float); p = p[p > 0]; return float(-(p * np.log2(p)).sum())
def G(p): p = np.asarray(p, float); return float(1 - (p ** 2).sum())
def Hc(counts): c = np.asarray(counts, float); return H(c / c.sum())
def Gc(counts): c = np.asarray(counts, float); return float(G(c / c.sum()))
def wavg(fn, kids): n = sum(sum(k) for k in kids); return sum(sum(k) / n * fn(k) for k in kids)
r2, r3 = (lambda v: f'{v:.2f}'), (lambda v: f'{v:.3f}')

# =============== A. golf: fourteen days, one tree (slide 108; Quinlan 1986) ===============
D = [l.split() for l in '''sunny hot high no no
sunny hot high yes no
overcast hot high no yes
rainy mild high no yes
rainy cool normal no yes
rainy cool normal yes no
overcast cool normal yes yes
sunny mild high no no
sunny cool normal no yes
rainy mild normal no yes
sunny mild normal yes yes
overcast mild high yes yes
overcast hot normal no yes
rainy mild high yes no'''.splitlines()]
COLS = ['Outlook', 'Temp.', 'Humidity', 'Windy', 'Play?']
def counts(rows): return [sum(r[4] == 'yes' for r in rows), sum(r[4] == 'no' for r in rows)]
def gain(rows, j):
    vals = sorted(set(r[j] for r in rows))
    return Hc(counts(rows)) - wavg(Hc, [counts([r for r in rows if r[j] == v]) for v in vals])
gains = {COLS[j]: round(gain(D, j), 3) for j in range(4)}
assert max(gains, key=gains.get) == 'Outlook'
sub = {v: [r for r in D if r[0] == v] for v in ('sunny', 'overcast', 'rainy')}
gs = {v: {COLS[j]: round(gain(rows, j), 3) for j in (1, 2, 3)} for v, rows in sub.items() if v != 'overcast'}
assert max(gs['sunny'], key=gs['sunny'].get) == 'Humidity' and max(gs['rainy'], key=gs['rainy'].get) == 'Windy'
leaf = lambda rows: counts(rows)
L = {'sh': leaf([r for r in sub['sunny'] if r[2] == 'high']), 'sn': leaf([r for r in sub['sunny'] if r[2] == 'normal']),
     'o': leaf(sub['overcast']), 'rf': leaf([r for r in sub['rainy'] if r[3] == 'no']), 'rt': leaf([r for r in sub['rainy'] if r[3] == 'yes'])}
assert all(min(c) == 0 for c in L.values())                     # every leaf is pure
nums['golf'] = dict(root=counts(D), H_root=r3(Hc(counts(D))), gains=gains, sunny=gs['sunny'], rainy=gs['rainy'], leaves=L)
g = ['<svg class="fig big xl" viewBox="0 0 640 300" role="img" aria-label="Left: a table of fourteen days with outlook, temperature, humidity, wind and whether we played. Right: the tree learned from it. Outlook first; sunny days are decided by humidity, rainy days by wind, overcast days are always yes.">']
TX = [8, 74, 120, 182, 226]; RH = 17.2; TY0 = 40
for j, c in enumerate(COLS): g.append(text(TX[j], TY0 - 8, c, 'sm', 'start', ' style="font-weight:700"'))
g.append(f'<line x1="4" y1="{TY0 - 3}" x2="266" y2="{TY0 - 3}" style="stroke:var(--ink-2);stroke-width:1.2"/>')
for i, r in enumerate(D):
    y = TY0 + 12 + i * RH
    if i % 2 == 0: g.append(f'<rect x="4" y="{f(y - 12)}" width="262" height="{f(RH)}" style="fill:var(--sunk)"/>')
    for j, v in enumerate(r[:4]): g.append(text(TX[j], y, v, 'sm', 'start'))
    g.append(f'<g class="{CY if r[4] == "yes" else CN}"><text class="pt h" x="{TX[4]}" y="{f(y)}" style="font-size:12px">{r[4]}</text></g>')
g.append(f'<g class="p-gold">{arrow(272, 150, 300, 150, "ps", 2.4)}</g>')
def cnt(c): return f'{c[0]} yes · {c[1]} no'
def leafbox(x, y, c):
    yes = c[1] == 0
    return box(x, y, 56, 26, CY if yes else CN, 'yes' if yes else 'no', 14) + text(x, y + 27, cnt(c), 'sm', 'middle')
g.append(edge(468, 46, 362, 104, 'sunny', -16) + edge(468, 46, 468, 238, None) + edge(468, 46, 576, 104, 'rainy', 16))
g.append(text(468, 150, 'overcast', 'sm', 'middle', f' style="{HALO}"'))
g.append(box(468, 34, 110, 30, 'p-slate', 'Outlook?', 15) + text(536, 26, cnt(counts(D)), 'sm', 'start'))
g.append(edge(362, 116, 330, 238, 'high', -16) + edge(362, 116, 400, 238, 'normal', 22))
g.append(edge(576, 116, 540, 238, 'no', -10) + edge(576, 116, 612, 238, 'yes', 12))
g.append(box(362, 108, 96, 28, 'p-teal', 'Humidity?', 14) + box(576, 108, 84, 28, 'p-teal', 'Windy?', 14))
g.append(leafbox(330, 246, L['sh']) + leafbox(400, 246, L['sn']) + leafbox(468, 246, L['o']) + leafbox(540, 246, L['rf']) + leafbox(608, 246, L['rt']))
g.append(text(290, 296, 'Each question splits the days; every path ends in an answer.', 'sm', 'start'))
g.append('</svg>'); out['golf'] = ''.join(g)

# =============== B. parts of a tree (slides 112, 113) ===============
g = ['<svg class="fig big" viewBox="0 0 640 262" role="img" aria-label="A tree labeled with its parts: the root node at the top, decision nodes that ask further questions, branches for the answers, leaves that hold predictions, the depth of each level, and a pruned branch drawn dashed.">']
for k, y in enumerate((30, 100, 170, 236)):
    g.append(f'<line x1="70" y1="{y}" x2="600" y2="{y}" style="stroke:var(--line);stroke-dasharray:2 5"/>' + text(8, y + 4, f'depth {k}', 'sm', 'start'))
g.append(edge(330, 30, 220, 100, 'yes', -14) + edge(330, 30, 440, 100, 'no', 14))
g.append(edge(220, 100, 160, 170, 'yes', -14) + edge(220, 100, 280, 170, 'no', 14))
g.append(edge(440, 100, 400, 170, 'yes', -14) + edge(440, 100, 500, 170, 'no', 14))
g.append(box(330, 30, 110, 30, 'p-slate', 'root node', 14))
g.append(box(220, 100, 110, 28, 'p-teal', 'decision node', 13) + box(440, 100, 110, 28, 'p-teal', 'decision node', 13))
g.append(box(160, 170, 70, 26, 'p-green', 'leaf', 13) + box(280, 170, 70, 26, 'p-green', 'leaf', 13) + box(400, 170, 70, 26, 'p-green', 'leaf', 13))
g.append(box(500, 170, 70, 26, 'p-green', 'leaf', 13))
g.append('<g class="p-slate f">' + text(392, 24, 'the first question;', 'pt', 'start', ' style="font-size:12px"') + text(392, 38, 'every example starts here', 'pt', 'start', ' style="font-size:12px"') + '</g>')
g.append('<g class="p-teal f">' + text(500, 96, 'tests one feature:', 'pt', 'start', ' style="font-size:12px"') + text(500, 110, 'is xⱼ &lt; t ?', 'pt', 'start', ' style="font-size:12px"') + '</g>')
g.append('<g class="f">' + text(240, 56, 'branch: one answer', 'sm', 'end', f' style="{HALO}"') + '</g>')
g.append('<g class="p-green f">' + text(88, 200, 'leaf: no more questions;', 'pt', 'start', ' style="font-size:12px"') + text(88, 214, 'it holds the prediction', 'pt', 'start', ' style="font-size:12px"') + '</g>')
g.append('<g class="f">' + edge(500, 170, 460, 236, None, 0, True) + edge(500, 170, 540, 236, None, 0, True)
         + box(460, 236, 54, 22, 'p-slate', 'leaf', 12, 6, ';stroke-dasharray:4 3;opacity:.7', False)
         + box(540, 236, 54, 22, 'p-slate', 'leaf', 12, 6, ';stroke-dasharray:4 3;opacity:.7', False)
         + f'<g class="p-rose"><path class="ps" d="M432,214 L568,256 M432,256 L568,214" style="stroke-width:2.2;opacity:.85"/>'
         + text(578, 230, 'pruning:', 'pt h', 'start', ' style="font-size:13px"') + text(578, 246, 'cut back', 'pt', 'start', ' style="font-size:12px"') + '</g></g>')
g.append('</svg>'); out['parts'] = ''.join(g)

# =============== C. boxes: each split cuts a box in two (slides 109, 119) ===============
PX0, PY0, PW, PH = 352, 14, 270, 228                       # the feature plane
T1, T2, T3, T4 = 0.36, 0.42, 0.62, 0.70                    # thresholds (fractions of the plane)
px = lambda u: PX0 + u * PW; py = lambda v: PY0 + PH - v * PH
REG = {'R1': ((0, 0, T1, T2), 'p-blue'), 'R2': ((0, T2, T1, 1), 'p-teal'), 'R3': ((T1, 0, 1, T3), 'p-gold'),
       'R4': ((T1, T3, T4, 1), 'p-purple'), 'R5': ((T4, T3, 1, 1), 'p-green')}
def region(k):
    (a, b, c, d), col = REG[k]
    return (f'<g class="{col}"><rect class="pf" x="{f(px(a))}" y="{f(py(d))}" width="{f(px(c) - px(a))}" height="{f(py(b) - py(d))}" style="stroke:none;opacity:.8"/>'
            f'<text class="pt h" x="{f((px(a) + px(c)) / 2)}" y="{f((py(b) + py(d)) / 2 + 6)}" text-anchor="middle" style="font-size:17px">{k}</text></g>')
def cut(x1, y1, x2, y2, lab, lx, ly, anchor='middle'):
    return (f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" style="stroke:var(--ink);stroke-width:2.2"/>' + text(lx, ly, lab, 'sm', anchor))
lf = lambda x, y, k: box(x, y, 44, 24, REG[k][1], k, 13)
g = ['<svg class="fig big c4-h14" viewBox="0 0 640 262" role="img" aria-label="Left: a tree with four questions and five leaves R1 to R5. Right: the same tree as five rectangles in the plane of x1 and x2, with the training points inside them. Each question adds one cut; each leaf owns one rectangle, and every point in a rectangle gets the same prediction.">']
g.append(f'<rect x="{PX0}" y="{PY0}" width="{PW}" height="{PH}" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1.4"/>')
g.append(text(PX0 + PW / 2, PY0 + PH + 18, 'x₁', 'h', 'middle') + text(PX0 - 22, PY0 + PH / 2 + 4, 'x₂', 'h', 'middle'))
R = np.random.default_rng(5); BP = []
while len(BP) < 34:
    u_, v_ = R.uniform(0.04, 0.96, 2)
    if abs(u_ - T1) < 0.04 or abs(v_ - T2) < 0.04 and u_ < T1 or abs(v_ - T3) < 0.04 and u_ > T1 or abs(u_ - T4) < 0.04 and v_ > T3: continue
    if all((u_ - a) ** 2 + (v_ - b) ** 2 > 0.085 ** 2 for a, b in BP): BP.append((u_, v_))
def regof(u_, v_):
    if u_ < T1: return 'R1' if v_ < T2 else 'R2'
    if v_ < T3: return 'R3'
    return 'R4' if u_ < T4 else 'R5'
BYES = {'R2', 'R4'}
nums['boxes'] = {k: sum(regof(*q) == k for q in BP) for k in REG}
g.append(box(150, 24, 76, 26, 'p-slate', 'x₁ &lt; t₁', 13))
# split 1
g.append('<g class="f">' + edge(150, 37, 76, 82, 'yes', -14) + edge(150, 37, 226, 82, 'no', 14)
         + box(76, 92, 76, 26, 'p-slate', 'x₂ &lt; t₂', 13) + box(226, 92, 76, 26, 'p-slate', 'x₂ &lt; t₃', 13)
         + cut(px(T1), py(0), px(T1), py(1), 't₁', px(T1), PY0 + PH + 18) + '</g>')
# split 2: left box
g.append('<g class="f">' + region('R1') + region('R2') + edge(76, 105, 46, 148, 'yes', -14) + edge(76, 105, 108, 148, 'no', 14)
         + lf(44, 160, 'R1') + lf(108, 160, 'R2') + cut(px(0), py(T2), px(T1), py(T2), 't₂', PX0 - 6, py(T2) + 4, 'end') + '</g>')
# split 3: right box
g.append('<g class="f">' + region('R3') + edge(226, 105, 192, 148, 'yes', -14) + edge(226, 105, 262, 148, 'no', 14)
         + lf(190, 160, 'R3') + box(264, 160, 76, 26, 'p-slate', 'x₁ &lt; t₄', 13)
         + cut(px(T1), py(T3), px(1), py(T3), 't₃', px(1) + 6, py(T3) + 4, 'start') + '</g>')
# split 4: top-right box
g.append('<g class="f">' + region('R4') + region('R5') + edge(264, 173, 232, 216, 'yes', -14) + edge(264, 173, 298, 216, 'no', 14)
         + lf(232, 228, 'R4') + lf(298, 228, 'R5') + cut(px(T4), py(T3), px(T4), py(1), 't₄', px(T4), PY0 - 2) + '</g>')
g.append('<g style="pointer-events:none">' + ''.join(mark(px(u_), py(v_), regof(u_, v_) in BYES, 6.2) for u_, v_ in BP) + '</g>')
g.append(legend(PX0 + PW - 84, PY0 + PH + 18, 'yes', 'no'))
g.append('</svg>'); out['boxes'] = ''.join(g)

# =============== D. entropy against the class mix, groups of eight sitting on the arch (slides 114, 115) ===============
EX0, EY0, EW, EH = 64, 222, 520, 176
ex = lambda p: EX0 + p * EW; ey = lambda h: EY0 - h * EH
Hp = lambda p: 0.0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
g = ['<svg class="fig big c4-h15" viewBox="0 0 640 262" role="img" aria-label="Entropy in bits against the fraction p of yes in a group. The curve is an arch: zero for a group that is all no or all yes, one bit for a half-and-half group. Groups of eight points with 0, 1, 2, 4, 6, 7 and 8 yes sit on the curve at their entropy.">']
g.append(f'<line class="axis" x1="{EX0}" y1="{EY0}" x2="{EX0 + EW + 10}" y2="{EY0}"/><line class="axis" x1="{EX0}" y1="{EY0}" x2="{EX0}" y2="{EY0 - EH - 14}"/>')
for h_ in (0, 0.5, 1):
    g.append(text(EX0 - 6, ey(h_) + 4, f'{h_:g}', 'sm', 'end') + (f'<line x1="{EX0}" y1="{f(ey(h_))}" x2="{EX0 + EW}" y2="{f(ey(h_))}" style="stroke:var(--line);opacity:.5"/>' if h_ else ''))
for p_ in (0, 0.25, 0.5, 0.75, 1): g.append(text(ex(p_), EY0 + 16, f'{p_:g}', 'sm', 'middle'))
g.append(text(EX0 + EW + 14, EY0 + 4, 'p', 'h', 'start', ' style="font-style:italic"') + text(EX0 + EW, EY0 + 34, 'p = fraction of yes in the group', 'sm', 'end'))
g.append(text(EX0 - 40, ey(0.5), 'entropy H (bits)', 'sm', 'middle', f' transform="rotate(-90 {EX0 - 40} {f(ey(0.5))})"'))
g.append(f'<g class="p-orange"><path class="ps" d="{path([(ex(p), ey(Hp(p))) for p in np.linspace(0, 1, 161)])}" style="fill:none;stroke-width:2.8"/></g>')
offs = [(-0.42, -0.5), (0.1, -0.62), (0.55, -0.25), (-0.6, 0.08), (-0.1, 0.0), (0.42, 0.3), (-0.3, 0.55), (0.18, 0.6)]
ent = {}; BR = 25
for k in (0, 1, 2, 4, 6, 7, 8):
    p = k / 8; h_ = Hp(p); ent[k] = round(h_, 3); cx = ex(p); cy = ey(h_)
    if k in (0, 8): cy -= BR + 2
    g.append(f'<g{" class=" + chr(34) + "f" + chr(34) if k not in (0, 8) else ""}>')
    g.append(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{BR}" style="fill:var(--surface);stroke:var(--p-orange);stroke-width:1.6"/>')
    for i, (a_, b_) in enumerate(offs): g.append(mark(cx + a_ * BR * 1.22, cy + b_ * BR * 1.22, i < k, 5))
    lx_ = cx + (BR + 6) * (1 if k < 4 else -1) if k != 4 else cx
    ly_ = cy - BR - 8 if k == 4 else cy - BR + 2 if k in (0, 8) else cy - 4
    g.append(f'<g class="p-orange">' + text(lx_, ly_, f'{h_:.2f}', 'pt h', 'middle' if k == 4 else 'start' if k < 4 else 'end', f' style="font-size:14px;{HALO}"') + '</g></g>')
g.append(legend(EX0 + 16, 16, 'yes', 'no'))
nums['entropy'] = ent
g.append('</svg>'); out['entropy'] = ''.join(g)

# =============== E. Gini: two random draws (slide 116) ===============
py_, pn_ = 0.6, 0.4
SQ0, SQY, SQ = 250, 22, 200
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="A node with 6 yes and 4 no points. Draw two points at random with replacement. A square shows the four outcomes by area: both yes 0.36, both no 0.16, and different labels 0.24 plus 0.24, which is 0.48, the Gini impurity.">']
g.append(f'<circle cx="104" cy="112" r="62" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1.4"/>')
bag = [(-0.55, -0.45), (-0.05, -0.62), (0.45, -0.4), (-0.62, 0.08), (-0.12, -0.08), (0.38, 0.1), (-0.4, 0.55), (0.08, 0.5), (0.55, 0.52), (0.72, -0.05)]
for i, (a, b) in enumerate(bag): g.append(mark(104 + a * 72, 112 + b * 72, i < 6, 7))
g.append(text(104, 196, 'node: 6 yes, 4 no', 'sm', 'middle') + text(104, 214, 'draw two, with replacement', 'sm', 'middle'))
g.append(f'<g class="p-gold">{arrow(178, 112, 226, 112, "ps", 2.2)}</g>')
cells = [((0, 0, py_, py_), 'p-blue', 'yes, yes', py_ * py_), ((py_, 0, 1, py_), 'p-gold', 'yes, no', py_ * pn_),
         ((0, py_, py_, 1), 'p-gold', 'no, yes', pn_ * py_), ((py_, py_, 1, 1), 'p-rose', 'no, no', pn_ * pn_)]
for (a, b, c, d), col, lab, pr in cells:
    hi = col == 'p-gold'
    g.append(f'<g class="{col}"><rect class="{"pd" if hi else "pf"}" x="{f(SQ0 + a * SQ)}" y="{f(SQY + b * SQ)}" width="{f((c - a) * SQ)}" height="{f((d - b) * SQ)}" style="stroke:var(--surface);stroke-width:2;{"opacity:.55" if hi else ""}"/></g>')
    g.append(text(SQ0 + (a + c) / 2 * SQ, SQY + (b + d) / 2 * SQ - 2, lab, 'sm', 'middle') + text(SQ0 + (a + c) / 2 * SQ, SQY + (b + d) / 2 * SQ + 14, f'{pr:.2f}', 'sm h', 'middle'))
g.append(text(SQ0 + py_ * SQ / 2, SQY - 6, 'first: yes 0.6', 'sm', 'middle') + text(SQ0 + (1 + py_) / 2 * SQ, SQY - 6, 'no 0.4', 'sm', 'middle'))
g.append(text(SQ0 - 6, SQY + py_ * SQ / 2, 'second:', 'sm', 'end') + text(SQ0 - 6, SQY + py_ * SQ / 2 + 14, 'yes 0.6', 'sm', 'end') + text(SQ0 - 6, SQY + (1 + py_) / 2 * SQ + 4, 'no 0.4', 'sm', 'end'))
gini64 = 1 - py_ ** 2 - pn_ ** 2; h64 = Hc([6, 4])
assert abs(gini64 - 2 * py_ * pn_) < 1e-12
g.append('<g class="p-gold f">' + text(470, 92, 'labels differ:', 'pt h', 'start', ' style="font-size:15px"') + text(470, 114, f'0.24 + 0.24 = {gini64:.2f}', 'pt h', 'start', ' style="font-size:15px"')
         + text(470, 140, f'= 1 − 0.6² − 0.4²', 'pt', 'start', ' style="font-size:14px"') + text(470, 162, '= Gini impurity G', 'pt', 'start', ' style="font-size:14px"') + '</g>')
nums['gini'] = dict(G=round(gini64, 4), H=r3(h64), G82=round(Gc([8, 2]), 4))
g.append('</svg>'); out['gini'] = ''.join(g)

CX0, CY0, CW, CH = 120, 134, 360, 110
cxp = lambda p: CX0 + p * CW; cyp = lambda v: CY0 - v * CH
g = ['<svg class="fig big c4-h9" viewBox="0 0 640 160" role="img" aria-label="Entropy and Gini impurity of a two-class node against the fraction p of one class. Both are 0 for a pure node and largest at p = 0.5: entropy reaches 1 bit, Gini reaches 0.5.">']
g.append(f'<line class="axis" x1="{CX0}" y1="{CY0}" x2="{CX0 + CW + 10}" y2="{CY0}"/><line class="axis" x1="{CX0}" y1="{CY0}" x2="{CX0}" y2="{CY0 - CH - 12}"/>')
for v_ in (0, 0.5, 1): g.append(text(CX0 - 8, cyp(v_) + 5, f'{v_:g}', 'sm', 'end', ' style="font-size:15px"') + (f'<line x1="{CX0}" y1="{f(cyp(v_))}" x2="{CX0 + CW}" y2="{f(cyp(v_))}" style="stroke:var(--line);opacity:.5"/>' if v_ else ''))
for p_ in (0, 0.5, 1): g.append(text(cxp(p_), CY0 + 20, f'{p_:g}', 'sm', 'middle', ' style="font-size:15px"'))
g.append(text(CX0 + CW + 16, CY0 + 6, 'p', 'h', 'start', ' style="font-style:italic;font-size:18px"'))
ps_ = np.linspace(0, 1, 161)
g.append(f'<g class="p-orange"><path class="ps" d="{path([(cxp(p), cyp(Hp(p))) for p in ps_])}" style="fill:none;stroke-width:3"/></g>')
g.append(f'<g class="p-teal"><path class="ps" d="{path([(cxp(p), cyp(2 * p * (1 - p))) for p in ps_])}" style="fill:none;stroke-width:3"/></g>')
g.append(f'<g class="p-orange">' + text(CX0 + CW + 34, cyp(0.92), 'entropy', 'pt h', 'start', ' style="font-size:18px"') + text(CX0 + CW + 34, cyp(0.92) + 20, 'max 1 bit', 'pt', 'start', ' style="font-size:16px"') + '</g>')
g.append(f'<g class="p-teal">' + text(CX0 + CW + 34, cyp(0.42), 'Gini', 'pt h', 'start', ' style="font-size:18px"') + text(CX0 + CW + 34, cyp(0.42) + 20, 'max 0.5', 'pt', 'start', ' style="font-size:16px"') + '</g>')
g.append(f'<line x1="{f(cxp(0.5))}" y1="{CY0}" x2="{f(cxp(0.5))}" y2="{f(cyp(1))}" style="stroke:var(--ink-2);stroke-dasharray:3 4;opacity:.7"/>')
g.append(text(cxp(0.5), cyp(1) - 9, 'most mixed: p = 0.5', 'sm', 'middle', ' style="font-size:15px"'))
g.append('</svg>'); out['gcurves'] = ''.join(g)

# =============== F. the ten applicants split two ways (slides 120-122, the section's own data) ===============
BAL = [12, 18, 25, 31, 38, 45, 52, 60, 71, 85]
RES = 'rent rent own rent rent own own rent own own'.split()
YES = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
cnt2 = lambda idx: [sum(YES[i] for i in idx), sum(1 - YES[i] for i in idx)]
ALL = list(range(10))
bl = cnt2([i for i in ALL if BAL[i] < 41.5]); br = cnt2([i for i in ALL if BAL[i] >= 41.5])
ro = cnt2([i for i in ALL if RES[i] == 'own']); rr = cnt2([i for i in ALL if RES[i] == 'rent'])
par = cnt2(ALL)
SB = dict(parG=Gc(par), parH=Hc(par), balG=wavg(Gc, [bl, br]), resG=wavg(Gc, [ro, rr]), balH=wavg(Hc, [bl, br]), resH=wavg(Hc, [ro, rr]))
SB.update(balGain=SB['parG'] - SB['balG'], resGain=SB['parG'] - SB['resG'], balIG=SB['parH'] - SB['balH'], resIG=SB['parH'] - SB['resH'])
assert (bl, br, ro, rr, par) == ([1, 4], [5, 0], [4, 1], [2, 3], [6, 4])
thr = [(a + b) / 2 for a, b in zip(BAL, BAL[1:])]
wg = {t: wavg(Gc, [cnt2([i for i in ALL if BAL[i] < t]), cnt2([i for i in ALL if BAL[i] >= t])]) for t in thr}
best = min(wg, key=wg.get); second = sorted(wg, key=wg.get)[1]
assert best == 41.5
mis = dict(a=wavg(Gc, [[300, 100], [100, 300]]), b=wavg(Gc, [[200, 400], [200, 0]]))
nums['split'] = {k: r3(v) for k, v in SB.items()} | dict(best=best, second=second, second_w=r3(wg[second]), mis={k: r3(v) for k, v in mis.items()},
                                                       G_rent=r2(Gc(rr)), G_own=r2(Gc(ro)), G_left=r2(Gc(bl)))
def bubble(cx, cy, c, r=30, seed=0):
    R = np.random.default_rng(seed); n = sum(c); pts = []
    while len(pts) < n:
        a, b = R.uniform(-1, 1, 2)
        if a * a + b * b < 0.62 and all((a - u) ** 2 + (b - v) ** 2 > 0.16 for u, v in pts): pts.append((a, b))
    s = f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{r}" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1.3"/>'
    for i, (a, b) in enumerate(pts): s += mark(cx + a * r, cy + b * r, i < c[0], 5.5)
    return s
def half(x0, title, kids, labs, w, gain_, col):
    s = f'<g class="{col}">' + text(x0 + 140, 18, title, 'pt h', 'middle', ' style="font-size:15px"') + '</g>'
    s += bubble(x0 + 140, 66, par, 32, 7) + text(x0 + 186, 70, f'G = {SB["parG"]:.2f}', 'sm', 'start')
    for k, (c, lab) in enumerate(zip(kids, labs)):
        cx = x0 + 70 + 140 * k
        s += edge(x0 + 140, 98, cx, 136, lab, -30 if k == 0 else 30)
        s += bubble(cx, 162, c, 28, 11 + k) + text(cx, 206, f'{c[0]} yes, {c[1]} no', 'sm', 'middle') + text(cx, 222, f'G = {Gc(c):.2f}', 'sm', 'middle')
    s += f'<g class="{col}">' + text(x0 + 140, 246, f'weighted {w:.2f}  →  gain {gain_:.2f}', 'pt h', 'middle', ' style="font-size:14px"') + '</g>'
    return s
g = ['<svg class="fig big xl" viewBox="0 0 640 276" role="img" aria-label="Ten applicants, 6 repaid and 4 defaulted, split two ways. By balance below 41.5 thousand: children with 1 yes and 4 no, and 5 yes; weighted Gini 0.16, gain 0.32. By residence: owners 4 yes and 1 no, renters 2 yes and 3 no; weighted Gini 0.40, gain 0.08.">']
g.append(half(0, 'Split on balance', [bl, br], ['&lt; 41.5', '≥ 41.5'], SB['balG'], SB['balGain'], 'p-green'))
g.append(f'<line x1="320" y1="10" x2="320" y2="252" style="stroke:var(--line)"/>')
g.append('<g class="f">' + half(340, 'Split on residence', [ro, rr], ['own', 'rent'], SB['resG'], SB['resGain'], 'p-purple') + '</g>')
g.append(legend(250, 268, 'repaid', 'default'))
g.append('</svg>'); out['split'] = ''.join(g)

# =============== F2. thirty loans, balance vs residence, entropy (slides 120-122) ===============
L30 = dict(par=[16, 14], bal=[[12, 1], [4, 13]], res=[[7, 1], [4, 6], [5, 7]])
assert sum(map(sum, L30['bal'])) == 30 and sum(map(sum, L30['res'])) == 30 and [sum(c[0] for c in L30[k]) for k in ('bal', 'res')] == [16, 16]
E30 = dict(par=Hc(L30['par']), bal=[Hc(c) for c in L30['bal']], res=[Hc(c) for c in L30['res']])
E30['balw'] = wavg(Hc, L30['bal']); E30['resw'] = wavg(Hc, L30['res'])
E30['balIG'] = E30['par'] - E30['balw']; E30['resIG'] = E30['par'] - E30['resw']
nums['loans30'] = {k: (r3(v) if not isinstance(v, list) else [r3(x) for x in v]) for k, v in E30.items()} | dict(ratio=round(E30['balIG'] / E30['resIG'], 2))
def sun(cx, cy, c, r, seed):
    n = sum(c); lab = np.r_[np.ones(c[0], int), np.zeros(c[1], int)]; np.random.default_rng(seed).shuffle(lab)
    s_ = f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{r}" style="fill:var(--surface);stroke:var(--ink-2);stroke-width:1.3"/>'
    for i in range(n):
        rr = r * 0.8 * math.sqrt((i + 0.5) / n); th = i * 2.39996
        s_ += mark(cx + rr * math.cos(th), cy + rr * math.sin(th), lab[i] == 1, 4.6)
    return s_
def tally(c): return f'{c[0]} ● · {c[1]} ★'
def loanfig(kids, labs, xs, rs, title):
    s_ = [f'<svg class="fig" viewBox="0 0 300 268" role="img" aria-label="{title}">']
    s_.append(sun(150, 56, L30['par'], 50, 1) + text(214, 30, '30 loans', 'sm', 'start') + text(214, 46, tally(L30['par']), 'sm', 'start'))
    for k, (c, lab, x, r) in enumerate(zip(kids, labs, xs, rs)):
        s_.append(edge(150, 106, x, 196 - r, lab, -22 if x < 150 else 22 if x > 150 else 0))
        s_.append(sun(x, 196, c, r, 10 + k) + text(x, 196 + r + 18, tally(c), 'sm', 'middle', ' style="font-weight:700"')
                  + f'<g class="p-orange">' + text(x, 196 + r + 34, f'H = {Hc(c):.3f}', 'pt sm', 'middle', ' style="font-weight:700"') + '</g>')
    s_.append('</svg>')
    return ''.join(s_)
out['bal30'] = loanfig(L30['bal'], ['&lt; 50K', '≥ 50K'], [72, 228], [36, 40],
                       f'Thirty loans, 16 written off (dots) and 14 not (stars), split by balance. Below 50 thousand: 12 dots and 1 star, entropy {E30["bal"][0]:.3f}. At or above 50 thousand: 4 dots and 13 stars, entropy {E30["bal"][1]:.3f}.')
out['res30'] = loanfig(L30['res'], ['own', 'rent', 'other'], [50, 150, 250], [30, 33, 35],
                       f'The same thirty loans split by residence. Own: 7 dots and 1 star, entropy {E30["res"][0]:.3f}. Rent: 4 dots and 6 stars, entropy {E30["res"][1]:.3f}. Other: 5 dots and 7 stars, entropy {E30["res"][2]:.3f}.')
out.update(l_par=r3(E30['par']), l_b1=r3(E30['bal'][0]), l_b2=r3(E30['bal'][1]), l_bw=r3(E30['balw']), l_big=r3(E30['balIG']),
           l_o=r3(E30['res'][0]), l_r=r3(E30['res'][1]), l_t=r3(E30['res'][2]), l_rw=r3(E30['resw']), l_rig=r3(E30['resIG']),
           l_big2=r2(E30['balIG']), l_rig2=r2(E30['resIG']), l_ratio=f"{E30['balIG'] / E30['resIG']:.1f}")

# =============== CART (Gini or squared error), used by the animation data, regression and instability ===============
def thresholds(v): u = np.unique(v); return (u[:-1] + u[1:]) / 2
def best_split(X, y, kind):
    n = len(y); bestv = None
    if kind == 'gini':
        pc = np.bincount(y, minlength=2); base = G(pc / n)
    else: base = ((y - y.mean()) ** 2).sum()
    for j in range(X.shape[1]):
        for t in thresholds(X[:, j]):
            m = X[:, j] < t
            if kind == 'gini': w = wavg(Gc, [np.bincount(y[m], minlength=2), np.bincount(y[~m], minlength=2)])
            else: w = ((y[m] - y[m].mean()) ** 2).sum() + ((y[~m] - y[~m].mean()) ** 2).sum()
            if bestv is None or base - w > bestv[0] + 1e-12: bestv = (base - w, j, t)
    return bestv
def fit(X, y, depth, kind='gini', minleaf=1):
    node = dict(n=len(y), val=(np.bincount(y, minlength=2) if kind == 'gini' else float(y.mean())))
    if depth == 0 or len(y) < 2 * minleaf or (kind == 'gini' and node['val'].min() == 0): return node
    b = best_split(X, y, kind)
    if b is None or b[0] <= 1e-12: return node
    m = X[:, b[1]] < b[2]
    node.update(j=b[1], t=b[2], gain=b[0], L=fit(X[m], y[m], depth - 1, kind, minleaf), R=fit(X[~m], y[~m], depth - 1, kind, minleaf))
    return node
def predict(node, x):
    while 'j' in node: node = node['L'] if x[node['j']] < node['t'] else node['R']
    return node['val']
def leaves(node, box=(0, 1, 0, 1)):
    if 'j' not in node: return [(box, node)]
    x0, x1, y0, y1 = box
    if node['j'] == 0: return leaves(node['L'], (x0, min(x1, node['t']), y0, y1)) + leaves(node['R'], (max(x0, node['t']), x1, y0, y1))
    return leaves(node['L'], (x0, x1, y0, min(y1, node['t']))) + leaves(node['R'], (x0, x1, max(y0, node['t']), y1))

# =============== G. data for the c4dtscan animation (slide 118) ===============
for seed in range(4000):
    R = np.random.default_rng(seed)
    n_scan = 16; Xs = np.round(R.uniform(0.04, 0.96, (n_scan, 2)), 2)
    ys = ((Xs[:, 1] > 0.5) & (Xs[:, 0] < 0.66)).astype(int)            # 1 = yes
    if not 5 <= ys.sum() <= 8: continue
    if min(np.abs(Xs[i] - Xs[j]).max() for i in range(16) for j in range(i)) < 0.09: continue
    if len(np.unique(Xs[:, 0])) < 16 or len(np.unique(Xs[:, 1])) < 16: continue
    T = fit(Xs, 1 - ys, 2)                                              # class 0 = yes in the bincount
    if T.get('j') != 1 or 'j' not in T['L'] and 'j' not in T['R']: continue
    acc = np.mean([np.argmax(predict(T, x)) == 1 - yy for x, yy in zip(Xs, ys)])
    b1 = max(best_split(Xs[:, :1], 1 - ys, 'gini')[0], 0)
    if acc == 1 and b1 < T['gain'] - 0.06 and b1 > 0.03: break
else: raise SystemExit('no seed for the scan animation')
kids = [k for k in ('L', 'R') if 'j' in T[k]]
nums['scan'] = dict(seed=seed, yes=int(ys.sum()), root=dict(j=int(T['j']), t=round(float(T['t']), 3), gain=r3(T['gain']), best_x1_gain=r3(b1)),
                    kids={k: dict(j=int(T[k]['j']), t=round(float(T[k]['t']), 3), gain=r3(T[k]['gain']), n=T[k]['n']) for k in kids},
                    leaves=len(leaves(T)), candidates_root=int(sum(len(thresholds(Xs[:, j])) for j in (0, 1))))
out['scan_json'] = json.dumps(dict(x=Xs[:, 0].tolist(), y=Xs[:, 1].tolist(), c=ys.tolist()), separators=(',', ':'))

# =============== H. regression trees: staircases (slide 117) ===============
R = np.random.default_rng(3)
xr = np.sort(R.uniform(0, 10, 40)); yr = 2 * np.sin(xr / 1.5) + 0.25 * xr + R.normal(0, 0.35, 40)
Xr = xr[:, None]
RX0, RX1, RY0, RY1 = 0, 196, 28, 150          # one panel; three panels side by side
ylo, yhi = yr.min() - 0.6, yr.max() + 0.6
reg, rawmse = {}, {}
g = ['<svg class="fig big c4-h13" viewBox="0 0 640 176" role="img" aria-label="Forty points with a wavy trend, fitted by regression trees of depth 1, 2 and 5. Each fit is a staircase: one flat step per leaf. Depth 1 has two steps, depth 2 four, depth 5 follows the noise.">']
for k, (dep, col) in enumerate(((1, 'p-teal'), (2, 'p-blue'), (5, 'p-purple'))):
    Tr = fit(Xr, yr, dep, 'mse'); pr = np.array([predict(Tr, [v]) for v in xr])
    mse = float(((yr - pr) ** 2).mean()); nl = len(leaves(Tr, (0, 10, 0, 1)))
    reg[dep] = dict(leaves=nl, mse=r3(mse)); rawmse[dep] = mse
    x0 = 18 + k * 212
    sx = lambda v: x0 + v / 10 * (RX1 - RX0); sy = lambda v: RY1 - (v - ylo) / (yhi - ylo) * (RY1 - RY0)
    g.append(f'<line class="axis" x1="{f(x0)}" y1="{RY1}" x2="{f(x0 + RX1)}" y2="{RY1}"/><line class="axis" x1="{f(x0)}" y1="{RY1}" x2="{f(x0)}" y2="{RY0 - 4}"/>')
    for a, b in zip(xr, yr): g.append(f'<circle cx="{f(sx(a))}" cy="{f(sy(b))}" r="2.8" style="fill:var(--ink-2);opacity:.75"/>')
    grid = np.linspace(0, 10, 801); pg = np.array([predict(Tr, [v]) for v in grid])
    pts = []
    for i, (a, b) in enumerate(zip(grid, pg)):
        if i and b != pg[i - 1]: pts.append((sx(a), sy(pg[i - 1])))
        pts.append((sx(a), sy(b)))
    g.append(f'<g class="{col}"><path class="ps" d="{path(pts)}" style="fill:none;stroke-width:2.6"/>'
             + text(x0 + RX1 / 2, 18, f'depth {dep}: {nl} leaves', 'pt h', 'middle', ' style="font-size:14px"') + '</g>')
    g.append(text(x0 + RX1 / 2, RY1 + 18, f'training error {mse:.2f}', 'sm', 'middle'))
sse = lambda v: float(((np.array(v) - np.mean(v)) ** 2).sum())
nums['regr'] = dict(trees=reg, ex_one=sse([1, 3, 8, 10]), ex_two=sse([1, 3]) + sse([8, 10]))
g.append('</svg>'); out['regr'] = ''.join(g)

# =============== I. instability: two bootstrap samples, two trees (slide 123) ===============
for seed in range(3000):
    R = np.random.default_rng(seed)
    Xu = R.uniform(0, 1, (60, 2)); yu = (Xu[:, 0] + Xu[:, 1] + R.normal(0, 0.12, 60) > 1).astype(int)
    bs = [R.integers(0, 60, 60) for _ in range(2)]
    Ts = [fit(Xu[b], 1 - yu[b], 2) for b in bs]
    if Ts[0].get('j') == 0 and Ts[1].get('j') == 1 and all(len(leaves(t)) == 4 for t in Ts): break
else: raise SystemExit('no seed for the instability figure')
US = 168; UY0 = 28; COLC = (160, 480)
g = ['<svg class="fig big xl c4-h20" viewBox="0 0 640 336" role="img" aria-label="Two bootstrap samples of the same sixty points, each with the tree of depth 2 fitted to it. The tree for the first sample asks about x1 first; the tree for the second asks about x2 first. Their boxes and their questions differ.">']
info = []
def qlab(nd): return f'x{"₁" if nd["j"] == 0 else "₂"} &lt; {nd["t"]:.2f} ?'
def isyes(nd): return nd['val'][0] >= nd['val'][1]
for k, (Tk, b) in enumerate(zip(Ts, bs)):
    cc = COLC[k]; x0 = cc - US / 2; sx = lambda v: x0 + v * US; sy = lambda v: UY0 + US - v * US
    s_ = []
    for (a0, a1, c0_, c1_), nd in leaves(Tk):
        s_.append(f'<g class="{CY if isyes(nd) else CN}"><rect class="pf" x="{f(sx(a0))}" y="{f(sy(c1_))}" width="{f(sx(a1) - sx(a0))}" height="{f(sy(c0_) - sy(c1_))}" style="stroke:none;opacity:.55"/></g>')
    def cuts(nd, bx):
        if 'j' not in nd: return ''
        x0_, x1_, y0_, y1_ = bx; t_ = nd['t']
        if nd['j'] == 0: ln_, bl_, br_ = (sx(t_), sy(y0_), sx(t_), sy(y1_)), (x0_, t_, y0_, y1_), (t_, x1_, y0_, y1_)
        else: ln_, bl_, br_ = (sx(x0_), sy(t_), sx(x1_), sy(t_)), (x0_, x1_, y0_, t_), (x0_, x1_, t_, y1_)
        return (f'<line x1="{f(ln_[0])}" y1="{f(ln_[1])}" x2="{f(ln_[2])}" y2="{f(ln_[3])}" style="stroke:var(--ink-2);stroke-width:1.4"/>'
                + cuts(nd['L'], bl_) + cuts(nd['R'], br_))
    s_.append(cuts(Tk, (0, 1, 0, 1)))
    for i in np.unique(b): s_.append(mark(sx(Xu[i, 0]), sy(Xu[i, 1]), yu[i] == 1, 4))
    j, t = Tk['j'], Tk['t']
    ln = (sx(t), sy(0), sx(t), sy(1)) if j == 0 else (sx(0), sy(t), sx(1), sy(t))
    s_.append(f'<g class="p-gold"><line class="ps" x1="{f(ln[0])}" y1="{f(ln[1])}" x2="{f(ln[2])}" y2="{f(ln[3])}" style="stroke-width:3.4"/></g>')
    s_.append(f'<rect x="{f(x0)}" y="{UY0}" width="{US}" height="{US}" style="fill:none;stroke:var(--ink-2);stroke-width:1.2"/>')
    s_.append(text(cc, 18, f'sample {k + 1}', 'h', 'middle', ' style="font-size:15px"') + text(cc, UY0 + US + 14, 'x₁', 'sm', 'middle') + text(x0 - 8, UY0 + US / 2 + 4, 'x₂', 'sm', 'end'))
    # its tree
    RY, CYk, LY = 228, 270, 312
    s_.append(edge(cc, RY + 12, cc - 74, CYk - 12, 'yes', -16) + edge(cc, RY + 12, cc + 74, CYk - 12, 'no', 16))
    for side, kid in ((-1, Tk['L']), (1, Tk['R'])):
        xk = cc + side * 74
        if 'j' in kid:
            s_.append(edge(xk, CYk + 12, xk - 36, LY - 11) + edge(xk, CYk + 12, xk + 36, LY - 11))
            s_.append(box(xk, CYk, 96, 26, 'p-slate', qlab(kid), 13))
            for sd2, lf_ in ((-1, kid['L']), (1, kid['R'])): s_.append(box(xk + sd2 * 36, LY, 50, 22, CY if isyes(lf_) else CN, 'yes' if isyes(lf_) else 'no', 13))
        else:
            s_.append(box(xk, CYk, 50, 22, CY if isyes(kid) else CN, 'yes' if isyes(kid) else 'no', 13))
    s_.append(box(cc, RY, 104, 28, 'p-gold', qlab(Tk), 14))
    g.append((f'<g class="f">' if k else '<g>') + ''.join(s_) + '</g>')
    info.append(dict(root=f'x{j + 1} < {t:.2f}', unique=int(len(np.unique(b))), acc=r3(np.mean([np.argmax(predict(Tk, x)) == 1 - yy for x, yy in zip(Xu, yu)]))))
g.append(f'<line x1="320" y1="8" x2="320" y2="326" style="stroke:var(--line)"/>')
g.append(legend(546, 18, 'yes', 'no'))
g.append('</svg>'); out['unstable'] = ''.join(g)
nums['unstable'] = dict(seed=seed, trees=info)

# numbers quoted in the prose (layout48 fills @@key@@ with them)
kR = T[kids[0]]
out.update(
    g_H=r3(Hc(counts(D))), g_out=f"{gains['Outlook']:.3f}", g_hum=f"{gains['Humidity']:.3f}", g_wind=f"{gains['Windy']:.3f}", g_temp=f"{gains['Temp.']:.3f}",
    e2=r3(ent[2]), sp_balH=r3(SB['balIG']), sp_resH=r3(SB['resIG']), sp_second=f"{second:g}", sp_second_w=r3(wg[second]),
    mis_a=r3(mis['a']), mis_b=r3(mis['b']),
    sc_n=str(n_scan), sc_yes=str(int(ys.sum())), sc_cand=str(nums['scan']['candidates_root']), sc_x1=r2(float(nums['scan']['root']['best_x1_gain'])), sc_t=f"{T['t']:.3f}".rstrip('0'), sc_gain=r2(T['gain']),
    sc_kside='above' if kids[0] == 'R' else 'below', sc_kn=str(kR['n']), sc_kj='x₁' if kR['j'] == 0 else 'x₂', sc_kt=f"{kR['t']:.3f}".rstrip('0'), sc_kgain=r2(kR['gain']),
    sc_leaves=str(nums['scan']['leaves']),
    rg1=r2(rawmse[1]), rg2=r2(rawmse[2]), rg5=r2(rawmse[5]), rg5l=str(reg[5]['leaves']),
    un1=info[0]['root'].replace('x1', 'x₁').replace('x2', 'x₂').replace('<', '&lt;'), un2=info[1]['root'].replace('x1', 'x₁').replace('x2', 'x₂').replace('<', '&lt;'),
    unq1=str(info[0]['unique']), unq2=str(info[1]['unique']))

json.dump(out, open('fig48.json', 'w'))
print(json.dumps(nums, indent=1, default=str))
