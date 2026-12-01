"""Section 3.4 figures: the pump table, the design matrix, raw data to vectors, one-hot encoding,
scaling before/after, why scale matters, missing values, the split bar, duplicates (a score too good
to be true), splitting data in time, and the safe order (all numbers computed here).
    cd tools/figures && uv run --no-project --python 3.12 --with numpy==1.26.4 python fig34.py
Every text label is registered with an estimated box; the script stops if a label leaves the viewBox
(6 px margin) or overlaps another label or a registered mark."""
import json, os, sys
import numpy as np
from svgkit import f, arrow, tex
from units import IC
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'site', 'py'))
from course import two_classes, train_test_split, accuracy
out, nums = {}, {}

# ------------------------------------------------------------------ label bookkeeping
class Fig:
    CW = {'h': 8.5, 'sm': 6.0}
    FS = {'h': 15, 'sm': 11}
    def __init__(self, name, W, H, label):
        self.name, self.W, self.H, self.g, self.boxes, self.obs = name, W, H, [], [], []
        self.g.append(f'<svg class="fig big" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">')
    def add(self, s): self.g.append(s)
    def box(self, x0, y0, x1, y1, what):
        self.boxes.append((x0, y0, x1, y1, what))
    def ob(self, x0, y0, x1, y1, what='mark'): self.obs.append((x0, y0, x1, y1, what))
    def T(self, x, y, s, cls='', anchor='start', style='', reg=True, cw=None):
        """svg <text>; registers its estimated box."""
        cl = cls.split()
        k = 'h' if 'h' in cl else 'sm' if 'sm' in cl else ''
        fs = self.FS.get(k, 13); w = len(s) * (cw or self.CW.get(k, 7.2))
        x0 = {'start': x, 'middle': x - w / 2, 'end': x - w}[anchor]
        if reg: self.box(x0, y - 0.78 * fs, x0 + w, y + 0.22 * fs, s)
        c = f' class="{cls}"' if cls else ''
        a = f' text-anchor="{anchor}"' if anchor != 'start' else ''
        st = f' style="{style}"' if style else ''
        return f'<text{c} x="{f(x)}" y="{f(y)}"{a}{st}>{s}</text>'
    def M(self, x, y, content, w, cls='', anchor='start', fs=None):
        """MathJax label (svgkit.tex) with a hand-estimated width w."""
        fs2 = fs or (12 if 'sm' in cls.split() else 16 if 'h' in cls.split() else 14)
        x0 = {'start': x, 'middle': x - w / 2, 'end': x - w}[anchor]
        self.box(x0, y - 0.85 * fs2, x0 + w, y + 0.3 * fs2, content)
        return tex(x, y, content, cls, anchor, fs)
    def done(self):
        m = 6
        for b in self.boxes:
            assert b[0] >= m and b[2] <= self.W - m and b[1] >= m - 3 and b[3] <= self.H - m + 2, (self.name, 'outside', b)
        for i, a in enumerate(self.boxes):
            for b in self.boxes[i + 1:] + self.obs:
                if a[0] < b[2] - 0.5 and b[0] < a[2] - 0.5 and a[1] < b[3] - 0.5 and b[1] < a[3] - 0.5:
                    raise AssertionError((self.name, 'overlap', a, b))
        self.g.append('</svg>'); out[self.name] = ''.join(self.g)

def cell(F, x, y, w, h, s, col=None, cls='pf', tcls='ink', anchor='middle', style=''):
    """A table cell: optional palette rect plus centered (or right-aligned) text that must fit."""
    r = ''
    if col: r += f'<g class="{col}"><rect class="{cls}" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"{" style=" + chr(34) + style + chr(34) if style else ""}/></g>'
    if s != '':
        tx = {'middle': x + w / 2, 'end': x + w - 8, 'start': x + 8}[anchor]
        t = F.T(tx, y + h / 2 + 4.5, s, tcls, anchor)
        bx = F.boxes[-1]; assert bx[2] - bx[0] <= w - 4, (F.name, 'cell too narrow', s)
        r += f'<g class="{col}">{t}</g>' if col and 'pt' in tcls else t
    return r

# ------------------------------------------------------------------ the pump data (exactly as in cell c03-s04-encode)
temp = np.array([71.0, 64.5, 80.2, 69.3, 75.8, 66.1])
vib = np.array([2.9, 2.1, 4.6, 3.0, 3.8, 2.4])
kind = np.array(["gear", "piston", "gear", "centrifugal", "piston", "gear"])
y = np.array([0, 0, 1, 0, 1, 0])
cats = np.unique(kind)
onehot = (kind[:, None] == cats[None, :]).astype(float)
X = np.c_[temp, vib, onehot]
nums['X shape'] = X.shape
CATCOL = {'centrifugal': 'p-purple', 'gear': 'p-green', 'piston': 'p-gold'}
FEAT, LAB, HI = 'p-teal', 'p-orange', 'p-maroon'
TR, VA, TE = 'p-blue', 'p-gold', 'p-rose'          # training, validation, test in every figure

# ---- A. the table: features, label, one example ----
F = Fig('table', 640, 280, 'The six-pump table. The columns temperature, vibration and pump type are the features, what the model sees. The column failed within 30 days is the label, what it predicts. Row 3 is outlined: one example.')
cw = [44, 124, 122, 100, 148]; xs = np.r_[8, 8 + np.cumsum(cw)]; top, hh, rh = 82, 30, 28
F.add(f'<g class="{FEAT}"><path class="ps" d="M{xs[1] + 4},50 v-8 H{xs[4] - 4} v8" style="stroke-width:2"/>'
      + F.T((xs[1] + xs[4]) / 2, 18, 'features', 'pt h', 'middle') + F.T((xs[1] + xs[4]) / 2, 33, 'what the model sees', 'pt sm', 'middle') + '</g>')
F.add(f'<g class="{LAB}"><path class="ps" d="M{xs[4] + 4},50 v-8 H{xs[5] - 4} v8" style="stroke-width:2"/>'
      + F.T((xs[4] + xs[5]) / 2, 18, 'label', 'pt h', 'middle') + F.T((xs[4] + xs[5]) / 2, 33, 'what it predicts', 'pt sm', 'middle') + '</g>')
heads = ['Pump', 'Temperature (°C)', 'Vibration (mm/s)', 'Type', 'Failed in 30 days']
for j, hd in enumerate(heads):
    col = None if j == 0 else FEAT if j < 4 else LAB
    F.add(cell(F, xs[j], top - hh + 4, cw[j], hh, hd, col or 'p-slate', 'pf', 'pt', style='stroke-width:1'))
for i in range(6):
    yy = top + 4 + i * rh
    vals = [str(i + 1), f'{temp[i]:.1f}', f'{vib[i]:.1f}', kind[i], 'yes' if y[i] else 'no']
    for j, v in enumerate(vals):
        col = None if j == 0 else FEAT if j < 4 else LAB
        F.add(f'<rect x="{xs[j]}" y="{yy}" width="{cw[j]}" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>')
        if col and j == 4: F.add(f'<g class="{LAB}"><rect class="pf" x="{xs[j]}" y="{yy}" width="{cw[j]}" height="{rh}" style="stroke-width:.8;fill-opacity:.8"/></g>')
        F.add(cell(F, xs[j], yy, cw[j], rh, v, None, tcls='ink', anchor='end' if j in (1, 2) else 'middle'))
yy = top + 4 + 2 * rh
F.add(f'<g class="{HI}"><rect class="ps" x="{xs[0] - 3}" y="{yy - 2}" width="{xs[5] - xs[0] + 6}" height="{rh + 4}" rx="4" style="stroke-width:3"/>'
      + arrow(612, yy + rh / 2, xs[5] + 8, yy + rh / 2, 'ps', 2.4)
      + F.T(596, yy - 22, 'one', 'pt h', 'middle') + F.T(596, yy - 6, 'example', 'pt h', 'middle') + '</g>')
F.add(F.T(8, 270, 'Pump is only a name for the row: neither a feature nor a label.', 'sm'))
F.done()

# ---- B. the design matrix X and the target y ----
F = Fig('matrix', 640, 270, 'The pump table as numbers. The design matrix X has 6 rows, one per pump, and 5 columns: temperature, vibration and three one-hot columns for the type. The target vector y has 6 entries, 1 for a pump that failed. Row 3 of X and entry 3 of y are outlined together: one example, x 3 and y 3.')
x0, top, cwm, rh = 118, 62, 58, 26
cols = ['temp', 'vib'] + list(cats)
heads = ['temp', 'vib', 'centr.', 'gear', 'piston']
F.add(f'<g class="{FEAT}"><path class="ps" d="M{x0 + 4},30 v-6 H{x0 + 5 * cwm - 4} v6" style="stroke-width:2"/>' + F.T(x0 + 2.5 * cwm, 16, 'd = 5 features (columns)', 'pt h', 'middle') + '</g>')
for j, hd in enumerate(heads):
    col = FEAT if j < 2 else CATCOL[cats[j - 2]]
    F.add(f'<g class="{col}">' + F.T(x0 + j * cwm + cwm / 2, 48, hd, 'pt sm', 'middle') + '</g>')
for i in range(6):
    yy = top + i * rh
    for j in range(5):
        v = X[i, j]; s = f'{v:.1f}' if j < 2 else f'{v:.0f}'
        col = None if j < 2 or v == 0 else CATCOL[cats[j - 2]]
        F.add(cell(F, x0 + j * cwm, yy, cwm, rh, s, col, 'pf', 'pt h' if col else 'ink', style='stroke-width:.8') if col else
              f'<rect x="{x0 + j * cwm}" y="{yy}" width="{cwm}" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>' + cell(F, x0 + j * cwm, yy, cwm, rh, s, None))
    F.add(f'<rect x="{x0 + 5 * cwm + 40}" y="{yy}" width="{cwm}" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>')
    F.add(f'<g class="{LAB}"><rect class="pf" x="{x0 + 5 * cwm + 40}" y="{yy}" width="{cwm}" height="{rh}" style="stroke-width:.8"/></g>' if y[i] else '')
    F.add(cell(F, x0 + 5 * cwm + 40, yy, cwm, rh, str(y[i]), None))
ylx = x0 + 5 * cwm + 40
F.add(f'<g class="{LAB}">' + F.T(ylx + cwm / 2, 48, 'failed', 'pt sm', 'middle') + '</g>')
# brackets around X and y
for (a, b) in [(x0, x0 + 5 * cwm), (ylx, ylx + cwm)]:
    F.add(f'<path class="axis" d="M{a + 6},{top - 2} h-7 v{6 * rh + 4} h7 M{b - 6},{top - 2} h7 v{6 * rh + 4} h-7" style="stroke:var(--ink);stroke-width:1.6"/>')
# n brace on the left
F.add(f'<g class="p-slate"><path class="ps" d="M{x0 - 14},{top + 2} h-6 V{top + 6 * rh - 2} h6" style="stroke-width:2"/>'
      + F.T(x0 - 26, top + 3 * rh - 4, 'n = 6', 'pt h', 'end') + F.T(x0 - 26, top + 3 * rh + 13, 'examples', 'pt sm', 'end') + F.T(x0 - 26, top + 3 * rh + 26, '(rows)', 'pt sm', 'end') + '</g>')
# the highlighted example
yy = top + 2 * rh
F.add(f'<g class="{HI}"><rect class="ps" x="{x0 - 4}" y="{yy - 2}" width="{5 * cwm + 8}" height="{rh + 4}" rx="4" style="stroke-width:3"/>'
      f'<rect class="ps" x="{ylx - 4}" y="{yy - 2}" width="{cwm + 8}" height="{rh + 4}" rx="4" style="stroke-width:3"/>'
      + arrow(560, yy + rh / 2, ylx + cwm + 8, yy + rh / 2, 'ps', 2.4) + '</g>')
F.add(f'<g class="{HI}">' + F.M(566, yy + rh / 2 + 5, r'\(x_3,\ y_3\)', 54, 'pt h') + F.T(566, yy + rh / 2 + 24, 'one example', 'pt sm') + '</g>')
F.add(F.M(x0 + 2.5 * cwm, 246, r'\(X \in \mathbb{R}^{6 \times 5}\)', 90, 'ink', 'middle', 17))
F.add(F.M(ylx + cwm / 2, 246, r'\(y \in \mathbb{R}^{6}\)', 64, 'ink', 'middle', 17))
F.done()

# ---- C. raw data to vectors: an image and a sentence ----
digit = ["0000000", "1111110", "0000010", "0000100", "0001000", "0010000", "0010000"]
P = np.array([[float(c) for c in r] for r in digit])
pad = np.pad(P, 1); nb = sum(pad[1 + di:8 + di, 1 + dj:8 + dj] for di in (-1, 0, 1) for dj in (-1, 0, 1)) / 9
img = np.round(255 * np.clip(0.85 * P + 0.35 * nb, 0, 1)).astype(int)
nums['image values'] = img.tolist()
corpus = ["the pump runs hot again", "the bearing is worn", "vibration is high today"]
vocab = sorted(set(" ".join(corpus).split())); ids = [vocab.index(w) for w in corpus[0].split()]
nums['vocab'] = vocab; nums['ids'] = ids
F = Fig('raw', 640, 270, f'Two kinds of unstructured data becoming numbers. Left: a 7 by 7 gray-scale image of the digit 7 is a grid of brightness values from 0 to 255, and listing them row by row gives a vector of 49 numbers. Right: the sentence the pump runs hot again is cut into 5 tokens, and each token is replaced by its number in a vocabulary of {len(vocab)} words, giving the sequence {", ".join(map(str, ids))}.')
F.add(f'<g class="p-blue">' + F.T(8, 20, 'An image', 'pt h') + '</g>')
c0 = 12; ix, iy = 8, 52
F.add(f'<rect x="{ix}" y="{iy}" width="{7 * c0}" height="{7 * c0}" style="fill:var(--surface);stroke:var(--line)"/>')
for r in range(7):
    for c in range(7):
        if img[r, c]: F.add(f'<rect x="{ix + c * c0}" y="{iy + r * c0}" width="{c0}" height="{c0}" style="fill:var(--ink);fill-opacity:{img[r, c] / 255:.2f}"/>')
F.add(F.T(ix + 3.5 * c0, iy + 7 * c0 + 16, '7 × 7 pixels', 'sm', 'middle'))
F.add('<g class="p-slate">' + arrow(ix + 7 * c0 + 6, iy + 3.5 * c0, ix + 7 * c0 + 32, iy + 3.5 * c0, 'ps', 2) + '</g>')
gx, gy, gc = 130, 32, 24
for r in range(7):
    for c in range(7):
        v = img[r, c]
        F.add(f'<rect x="{gx + c * gc}" y="{gy + r * gc}" width="{gc}" height="{gc}" style="fill:var(--surface);stroke:var(--line)"/>')
        if v: F.add(f'<g class="p-blue"><rect class="pd" x="{gx + c * gc}" y="{gy + r * gc}" width="{gc}" height="{gc}" style="opacity:{0.12 + 0.5 * v / 255:.2f}"/></g>')
        F.add(F.T(gx + c * gc + gc / 2, gy + r * gc + gc / 2 + 4, str(v), 'sm' if v < 100 else 'sm', 'middle', 'fill:var(--ink)'))
F.add(F.T(gx + 3.5 * gc, gy + 7 * gc + 18, 'brightness, 0 to 255', 'sm', 'middle'))
F.add('<g class="p-blue">' + F.M(gx + 3.5 * gc, gy + 7 * gc + 42, r'row by row: \(x \in \mathbb{R}^{49}\)', 160, 'pt', 'middle') + '</g>')
F.add('<line class="axis" x1="330" y1="14" x2="330" y2="258" style="stroke-dasharray:4 5"/>')
F.add('<g class="p-purple">' + F.T(346, 20, 'A sentence', 'pt h') + '</g>')
F.add(F.T(346, 50, '"the pump runs hot again"', '', 'start', 'font:italic 14px var(--read);fill:var(--ink)', cw=6.8))
words = corpus[0].split(); wx = 346; chips = []
for w_ in words:
    ww = max(len(w_) * 7.4 + 16, 34); chips.append((wx, ww)); wx += ww + 8
assert wx < 634
F.add('<g class="p-slate">' + arrow(470, 60, 470, 80, 'ps', 1.8) + '</g>')
F.add(F.T(480, 75, 'cut into tokens', 'sm'))
for (cx, ww), w_ in zip(chips, words):
    F.add(f'<g class="p-purple"><rect class="pf" x="{f(cx)}" y="86" width="{f(ww)}" height="26" rx="6"/>' + F.T(cx + ww / 2, 104, w_, 'pt', 'middle') + '</g>')
F.add('<g class="p-slate">' + arrow(470, 118, 470, 138, 'ps', 1.8) + '</g>')
F.add(F.T(480, 133, 'look up each token', 'sm'))
for (cx, ww), i_ in zip(chips, ids):
    F.add(f'<g class="p-purple"><rect class="pd" x="{f(cx)}" y="144" width="{f(ww)}" height="26" rx="6"/>' + F.T(cx + ww / 2, 162, str(i_), '', 'middle', 'fill:var(--surface);font-weight:700') + '</g>')
F.add('<g class="p-purple">' + F.T(346, 190, f'a sequence of {len(ids)} ids; its length varies', 'pt sm') + '</g>')
F.add(F.T(346, 212, f'vocabulary: {len(vocab)} words, alphabetical', 'sm'))
for k in range(3):
    F.add(F.T(346, 227 + 14 * k, ', '.join(f'{w} {i}' for i, w in enumerate(vocab) if 4 * k <= i < 4 * k + 4), 'sm'))
F.done()

# ---- D. one-hot encoding, and why not 1, 2, 3 ----
F = Fig('onehot', 640, 270, 'Left: the type column of the six pumps becomes three 0/1 columns, centrifugal, gear and piston, with a single 1 per row. Right, top: numbering the types 1, 2, 3 puts centrifugal and gear 1 apart but centrifugal and piston 2 apart. Right, bottom: with one-hot columns every pair of types is the same distance apart, 1.41.')
tx, ocx, ocw, top, rh = 8, 136, 70, 52, 28
F.add(cell(F, tx, top - 30, 96, 26, 'Type', 'p-slate', 'pf', 'pt', style='stroke-width:1'))
for j, c in enumerate(cats):
    F.add(cell(F, ocx + j * ocw, top - 30, ocw, 26, c, CATCOL[c], 'pf', 'pt sm', style='stroke-width:1'))
for i in range(6):
    yy = top + i * rh
    F.add(f'<rect x="{tx}" y="{yy}" width="96" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>')
    F.add(f'<g class="{CATCOL[kind[i]]}">' + F.T(tx + 48, yy + rh / 2 + 4.5, kind[i], 'pt', 'middle') + '</g>')
    for j, c in enumerate(cats):
        v = int(onehot[i, j])
        F.add(f'<rect x="{ocx + j * ocw}" y="{yy}" width="{ocw}" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>')
        F.add(cell(F, ocx + j * ocw, yy, ocw, rh, '1', CATCOL[c], 'pf', 'pt h', style='stroke-width:.8') if v else cell(F, ocx + j * ocw, yy, ocw, rh, '0', None, tcls='sm'))
F.add('<g class="p-slate">' + arrow(tx + 100, top + 3 * rh, ocx - 4, top + 3 * rh, 'ps', 2) + '</g>')
F.add(F.T(ocx + 1.5 * ocw, top + 6 * rh + 22, 'one 0/1 column per category', 'sm', 'middle'))
F.add('<line class="axis" x1="368" y1="10" x2="368" y2="262" style="stroke-dasharray:4 5"/>')
# right top: numbered 1, 2, 3
coded = {'centrifugal': 1, 'gear': 2, 'piston': 3}
px = {1: 410, 2: 500, 3: 590}; ly = 68
F.add('<g class="p-rose">' + F.T(384, 22, 'Numbered 1, 2, 3', 'pt h') + '</g>')
F.add(f'<line class="axis" x1="392" y1="{ly}" x2="612" y2="{ly}"/>')
for c, v in coded.items():
    F.add(f'<g class="{CATCOL[c]}"><circle class="pd" cx="{px[v]}" cy="{ly}" r="6"/>' + F.T(px[v], ly - 14, c, 'pt sm', 'middle') + '</g>')
    F.add(F.T(px[v], ly + 20, str(v), 'sm', 'middle'))
F.add(f'<g class="p-rose"><path class="ps" d="M{px[1]},{ly + 30} v6 H{px[2]} v-6" style="stroke-width:1.8"/>' + F.T((px[1] + px[2]) / 2, ly + 50, 'distance 1', 'pt sm', 'middle')
      + f'<path class="ps" d="M{px[1]},{ly + 58} v6 H{px[3]} v-6" style="stroke-width:1.8"/>' + F.T((px[1] + px[3]) / 2, ly + 78, 'distance 2: piston looks farther away', 'pt sm', 'middle') + '</g>')
# right bottom: one-hot, all pairs equal
d1 = float(np.linalg.norm(onehot[0] - onehot[1])); nums['one-hot distance'] = d1
F.add('<g class="p-teal">' + F.T(384, 172, f'One-hot: all pairs {d1:.2f} apart', 'pt h') + '</g>')
L_ = 80; hgt = L_ * np.sqrt(3) / 2; A_ = (450, 252); B_ = (450 + L_, 252); C_ = (450 + L_ / 2, 252 - hgt)
F.add('<g class="p-teal">' + f'<path class="ps" d="M{f(A_[0])},{f(A_[1])} L{f(B_[0])},{f(B_[1])} L{f(C_[0])},{f(C_[1])} z" style="stroke-width:1.8"/></g>')
for c, (vx, vy) in zip(['centrifugal', 'gear', 'piston'], [A_, B_, C_]):
    F.add(f'<g class="{CATCOL[c]}"><circle class="pd" cx="{f(vx)}" cy="{f(vy)}" r="6"/></g>')
F.add(f'<g class="{CATCOL["centrifugal"]}">' + F.T(A_[0] - 12, A_[1] + 4, 'centrifugal', 'pt sm', 'end') + '</g>')
F.add(f'<g class="{CATCOL["gear"]}">' + F.T(B_[0] + 12, B_[1] + 4, 'gear', 'pt sm') + '</g>')
F.add(f'<g class="{CATCOL["piston"]}">' + F.T(C_[0] + 12, C_[1] + 4, 'piston', 'pt sm') + '</g>')
F.add('<g class="p-teal">' + F.T((A_[0] + C_[0]) / 2 - 10, (A_[1] + C_[1]) / 2, f'{d1:.2f}', 'pt sm', 'end')
      + F.T((B_[0] + C_[0]) / 2 + 10, (B_[1] + C_[1]) / 2, f'{d1:.2f}', 'pt sm') + F.T((A_[0] + B_[0]) / 2, A_[1] - 6, f'{d1:.2f}', 'pt sm', 'middle') + '</g>')
F.done()

# ---- E. scaling: the same points on three rulers ----
t = np.array([60, 70, 80, 90.0]); new = 100.0
mu, sd = t.mean(), t.std(); z = (t - mu) / sd; znew = (new - mu) / sd
mm = (t - t.min()) / (t.max() - t.min()); mmnew = (new - t.min()) / (t.max() - t.min())
nums.update(mu=mu, sd=sd, z=z.round(2).tolist(), znew=round(znew, 2), minmax=mm.round(2).tolist(), mmnew=round(mmnew, 2))
F = Fig('scaled', 640, 262, f'The four training temperatures 60, 70, 80 and 90 and a new reading of 100, drawn on three rulers. In degrees; standardized with the training mean 75 and standard deviation {sd:.2f}, giving {", ".join(f"{v:.2f}" for v in z)} and {znew:.2f} for the new reading; and min-max scaled with the training minimum 60 and maximum 90, giving 0, 0.33, 0.67, 1 and 1.33. The points keep their places; only the numbers on the ruler change.')
X0, sx = 150, 10.0                       # x = X0 + (deg - 55) * sx
px_ = lambda deg: X0 + (deg - 55) * sx
rows = [('raw', '°C', None, lambda d: f'{d:g}', 70), ('standardized', '(x − 75) / 11.18', None, lambda d: f'{(d - mu) / sd:.2f}'.replace('-', '−'), 150),
        ('min-max', '(x − 60) / 30', None, lambda d: f'{(d - 60) / 30:.2f}'.rstrip('0').rstrip('.').replace('-', '−'), 230)]
F.add(f'<g class="p-slate"><line class="ps" x1="{px_(mu)}" y1="34" x2="{px_(mu)}" y2="244" style="stroke-dasharray:5 5;stroke-width:1.6"/>' + F.T(px_(mu), 26, 'training mean', 'pt sm', 'middle') + '</g>')
F.add('<g class="p-blue"><circle class="pd" cx="470" cy="14" r="5"/>' + F.T(480, 18, 'training values', 'pt sm') + '</g>')
F.add('<g class="p-orange"><circle class="pf" cx="574" cy="14" r="5" style="stroke-width:2.4"/>' + F.T(584, 18, 'new', 'pt sm') + '</g>')
for name, sub, _, lab, yy in rows:
    F.add(F.T(8, yy - 4, name, 'h') + F.T(8, yy + 12, sub, 'sm'))
    F.add(f'<line class="axis" x1="{px_(57)}" y1="{yy}" x2="{px_(103)}" y2="{yy}"/>')
    for d in list(t) + [new]:
        isnew = d == new
        F.add(f'<g class="{"p-orange" if isnew else "p-blue"}"><circle class="{"pf" if isnew else "pd"}" cx="{f(px_(d))}" cy="{yy}" r="6.5"{" style=" + chr(34) + "stroke-width:2.6" + chr(34) if isnew else ""}/>'
              + F.T(px_(d), yy - 13, lab(d), 'pt h' if not isnew else 'pt h', 'middle') + '</g>')
        F.ob(px_(d) - 6.5, yy - 6.5, px_(d) + 6.5, yy + 6.5)
    if yy < 230: F.add(''.join(f'<line class="axis" x1="{f(px_(d))}" y1="{yy + 9}" x2="{f(px_(d))}" y2="{yy + 58}" style="stroke-dasharray:2 4;opacity:.6"/>' for d in list(t) + [new]))
F.add('<g class="p-orange">' + F.T(px_(new) + 12, 250, 'above 1: outside the training range', 'pt sm', 'end') + '</g>')
F.done()

# ---- F. why scale matters: who contributes to the distance ----
dT, dV, sT, sV = 10.0, 0.5, 8.0, 1.0
raw = (dT ** 2, dV ** 2); std = ((dT / sT) ** 2, (dV / sV) ** 2)
draw_, dstd = float(np.sqrt(sum(raw))), float(np.sqrt(sum(std)))
shr = [100 * v / sum(raw) for v in raw]; shs = [100 * v / sum(std) for v in std]
nums.update(dist_raw=round(draw_, 2), dist_std=round(dstd, 2), share_raw=[round(v, 2) for v in shr], share_std=[round(v, 1) for v in shs])
F = Fig('units', 640, 236, f'Two pumps differ by 10 degrees and 0.5 millimeters per second. In raw units the distance between them is {draw_:.2f} and temperature makes up {shr[0]:.2f} percent of the squared distance, so vibration is invisible. With both features standardized (standard deviations 8 and 1) the distance is {dstd:.2f} and vibration makes up {shs[1]:.1f} percent.')
bx0, bw = 10, 620
for k, (title, sh, dist, yy) in enumerate([('Raw units', shr, draw_, 52), ('Standardized (σ = 8 °C and 1 mm/s)', shs, dstd, 156)]):
    w0 = bw * sh[0] / 100
    F.add(f'<g class="f">' if k else '<g>')
    F.add(F.T(bx0, yy - 14, title, 'h') + F.T(630, yy - 14, f'distance {dist:.2f}', 'h', 'end'))
    F.add(f'<g class="p-orange"><rect class="pf" x="{bx0}" y="{yy}" width="{f(w0)}" height="40" rx="4"/>' + F.T(bx0 + 12, yy + 25, f'temperature {sh[0]:.2f}%' if k == 0 else f'temperature {sh[0]:.1f}%', 'pt h') + '</g>')
    F.add(f'<g class="p-teal"><rect class="pd" x="{f(bx0 + w0)}" y="{yy}" width="{f(max(bw - w0, 2.5))}" height="40" rx="2"/>'
          + F.T(630, yy + 60, f'vibration {sh[1]:.2f}%' if k == 0 else f'vibration {sh[1]:.1f}%', 'pt h', 'end') + '</g>')
    F.add('</g>')
F.add(F.T(10, 228, 'Share of the squared distance between two pumps that differ by 10 °C and 0.5 mm/s', 'sm'))
F.done()

# ---- G. missing values: drop, fill in, flag ----
v = np.array([3.1, np.nan, 2.7, 3.4, 2.9]); med = float(np.nanmedian(v)); nums['median'] = med
F = Fig('missing', 640, 246, f'Five vibration readings, 3.1, missing, 2.7, 3.4 and 2.9, and three ways to handle the hole. Drop: the row is removed and four rows remain. Fill in: the hole gets the median of the four observed values, {med:.1f}. Flag: the hole is filled and a new 0/1 column records that the value was missing.')
panels = [('With a hole', 'p-slate', 'no reading'), ('Drop the row', 'p-rose', '4 rows left'), ('Fill in', 'p-teal', f'the median, {med:.1f}'), ('Flag it', 'p-purple', 'fill in, plus a 0/1 column')]
top, rh, cwv = 46, 30, 84
for k, (ttl, col, note) in enumerate(panels):
    x = 14 + k * 156
    F.add(f'<g class="f">' if k else '<g>')
    F.add(f'<g class="{col}">' + F.T(x + cwv / 2 if k < 3 else x + (cwv + 62) / 2, 20, ttl, 'pt h', 'middle') + '</g>')
    F.add(F.T(x + cwv / 2, top - 6, 'vib', 'sm', 'middle'))
    if k == 3: F.add(F.T(x + cwv + 6 + 28, top - 6, 'missing', 'sm', 'middle'))
    for i in range(5):
        yy = top + i * rh; miss = np.isnan(v[i])
        if k == 1 and miss:
            F.add(f'<g class="{col}"><rect class="ps" x="{x}" y="{yy}" width="{cwv}" height="{rh}" style="stroke-dasharray:4 4;stroke-width:1.4"/>'
                  f'<line class="ps" x1="{x - 4}" y1="{yy + rh / 2}" x2="{x + cwv + 4}" y2="{yy + rh / 2}" style="stroke-width:2"/></g>')
            continue
        if miss and k == 0:
            F.add(f'<g class="{col}"><rect class="ps" x="{x}" y="{yy}" width="{cwv}" height="{rh}" style="stroke-dasharray:4 4;stroke-width:1.6"/>' + F.T(x + cwv / 2, yy + rh / 2 + 5, '?', 'pt h', 'middle') + '</g>')
        elif miss:
            F.add(cell(F, x, yy, cwv, rh, f'{med:.1f}', col, 'pf', 'pt h', style='stroke-width:1.6'))
        else:
            F.add(f'<rect x="{x}" y="{yy}" width="{cwv}" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>' + cell(F, x, yy, cwv, rh, f'{v[i]:.1f}', None))
        if k == 3:
            F.add(cell(F, x + cwv + 6, yy, 56, rh, '1', col, 'pf', 'pt h', style='stroke-width:1.6') if miss else
                  f'<rect x="{x + cwv + 6}" y="{yy}" width="56" height="{rh}" style="fill:var(--surface);stroke:var(--line)"/>' + cell(F, x + cwv + 6, yy, 56, rh, '0', None, tcls='sm'))
    F.add(f'<g class="{col}">' + F.T(x + cwv / 2 if k < 3 else x + (cwv + 62) / 2, top + 5 * rh + 22, note, 'pt sm', 'middle') + '</g>')
    F.add('</g>')
F.add(F.T(14, 238, 'The median is computed from the training rows only.', 'sm'))
F.done()

# ---- H. the split: 120 examples at 60 / 20 / 20 (the default of the simulation c3split) ----
N = 120; ntr, nva = int(0.6 * N), int(0.2 * N); nte = N - ntr - nva
nums['split counts'] = (ntr, nva, nte)
F = Fig('split', 640, 236, f'A bar of {N} examples split into a training set of {ntr} (60 percent), a validation set of {nva} (20 percent) and a test set of {nte} (20 percent). Typical shares are 60 to 80 percent for training and 10 to 20 percent each for validation and test. Training fits the parameters, validation compares models and settings, the test set reports the final score, once.')
bx0, bw, by = 10, 620, 44
segs = [('Training', TR, ntr, '60 to 80%', ['fit the parameters:', 'make the loss small', 'on these examples']),
        ('Validation', VA, nva, '10 to 20%', ['compare models', 'and settings,', 'pick the best']),
        ('Test', TE, nte, '10 to 20%', ['estimate the error', 'on new data;', 'use it once'])]
x = bx0
for k, (nm, col, cnt, typ, role) in enumerate(segs):
    w = bw * cnt / N
    F.add(f'<g class="f">' if k else '<g>')
    F.add(f'<g class="{col}"><rect class="{"pd" if k == 0 else "pf"}" x="{f(x + 1)}" y="{by}" width="{f(w - 2)}" height="56" rx="6" style="stroke-width:2"/>')
    style = 'fill:var(--surface)' if k == 0 else ''
    F.add(F.T(x + w / 2, by + 24, nm, 'h' if k == 0 else 'pt h', 'middle', style) + F.T(x + w / 2, by + 43, f'{cnt} examples ({round(100 * cnt / N)}%)', 'sm' if k == 0 else 'pt sm', 'middle', style))
    F.add(F.T(x + w / 2, by - 12, f'typically {typ}', 'pt sm', 'middle'))
    for r, line in enumerate(role):
        F.add(F.T(x + w / 2, by + 82 + 17 * r, line, 'pt' if r == 0 else 'pt sm', 'middle', cw=7.2 if r == 0 else None))
    F.add('</g></g>')
    x += w
F.add(F.T(320, 222, 'Shuffle first, then cut. Each example lands in exactly one part.', '', 'middle'))
F.done()

# ---- I. duplicates: a test score too good to be true (the cell c03-s04-duplicates) ----
def nn(Xt, yt, Xq):
    d = ((Xq[:, None, :] - Xt[None, :, :]) ** 2).sum(axis=2); return yt[d.argmin(axis=1)]
Xd, yd = two_classes(300, separation=1.5, spread=1.0, seed=0)
Xn, yn = two_classes(3000, separation=1.5, spread=1.0, seed=1)
res = []
for name, A, b in [('Clean data', Xd, yd), ('Every row twice', np.r_[Xd, Xd], np.r_[yd, yd])]:
    a, B, c, d = train_test_split(A, b, test=0.25, seed=0)
    tw = float(np.mean([(a == r).all(axis=1).any() for r in B]))
    res.append((name, accuracy(c, nn(a, c, a)), accuracy(d, nn(a, c, B)), accuracy(yn, nn(a, c, Xn)), tw))
nums['duplicates'] = res
F = Fig('dups', 640, 262, 'Accuracy of a nearest-neighbor classifier on its training set, its test set and 3,000 new examples. ' + '; '.join(f'{r[0]}: training {r[1]:.3f}, test {r[2]:.3f}, new data {r[3]:.3f}' for r in res) + f'. With every row twice, {round(100 * res[1][4])} percent of the test rows have an identical twin in the training set: the test score rises close to the training score, and the score on new data does not.')
base, hmax = 200, 150
legend = [('training', TR), ('test set (reported)', TE), ('new data (true)', 'p-green')]
lx = 150
for nm, col in legend:
    F.add(f'<g class="{col}"><rect class="pd" x="{lx}" y="8" width="12" height="12" rx="2"/>' + F.T(lx + 18, 18, nm, 'pt sm') + '</g>'); lx += 18 + len(nm) * 6 + 26
for g_, (name, atr, ate, anew, tw) in enumerate(res):
    gx = 70 + g_ * 300
    F.add(f'<g class="f">' if g_ else '<g>')
    for j, (val, col) in enumerate(zip((atr, ate, anew), (TR, TE, 'p-green'))):
        bx = gx + j * 66; h = hmax * val
        F.add(f'<g class="{col}"><rect class="pd" x="{bx}" y="{f(base - h)}" width="54" height="{f(h)}" rx="3"/>' + F.T(bx + 27, base - h - 7, f'{val:.3f}', 'pt h', 'middle', cw=8.2) + '</g>')
    F.add(F.T(gx + 93, base + 22, name, 'h', 'middle'))
    F.add(F.T(gx + 93, base + 38, f'training minus test: {atr - ate:.3f}', 'sm', 'middle'))
    if g_: F.add(F.T(gx + 93, base + 53, f'{tw:.0%} of test rows have a twin in training', 'sm', 'middle'))
    F.add('</g>')
F.add(f'<line class="axis" x1="40" y1="{base}" x2="620" y2="{base}"/>')
F.done()

# ---- J. data in time: shuffled split vs split by time ----
r = np.random.default_rng(0); n = 60; day = np.arange(n)
s = 62 + 0.12 * day + 1.5 * np.sin(2 * np.pi * day / 7) + r.normal(0, 0.6, n)
def mae(tr, te): return float(np.abs(np.interp(day[te], day[tr], s[tr]) - s[te]).mean())
R = np.random.default_rng(100); perms = [R.permutation(n) for _ in range(500)]
shuf = [mae(np.sort(p[12:]), np.sort(p[:12])) for p in perms]
te_r, tr_r = np.sort(perms[0][:12]), np.sort(perms[0][12:])
e_draw, e_avg, e_max = mae(tr_r, te_r), float(np.mean(shuf)), float(np.max(shuf))
e_time = mae(np.arange(48), np.arange(48, 60))
nums.update(ts_drawn=round(e_draw, 2), ts_avg500=round(e_avg, 2), ts_max500=round(e_max, 2), ts_time=round(e_time, 2), ts_range=(round(s.min(), 1), round(s.max(), 1)))
F = Fig('time', 640, 270, f'Daily bearing temperature of one pump over 60 days, rising slowly with a weekly cycle. Top: a shuffled split puts 12 random days in the test set, between training days, and the test error is {e_draw:.2f} degrees. Bottom: a split by time trains on days 0 to 47 and tests on days 48 to 59, the future, and the test error is {e_time:.2f} degrees, about {e_time / e_avg:.1f} times the average over 500 shuffled splits ({e_avg:.2f}).')
tx0, tx1 = 40, 630; dx = (tx1 - tx0) / (n - 1)
smin, smax = s.min() - 0.4, s.max() + 0.4
for k, (title, err, tr, te, y0) in enumerate([('Shuffled split: test days sit between training days', e_draw, tr_r, te_r, 30),
                                              ('Split by time: train on the past, test on the future', e_time, np.arange(48), np.arange(48, 60), 152)]):
    ph = 82; sy = lambda v: y0 + 14 + ph * (smax - v) / (smax - smin)
    F.add(f'<g class="f">' if k else '<g>')
    F.add(F.T(8, y0, title, 'h') + f'<g class="{TE}">' + F.T(632, y0, f'test error {err:.2f} °C', 'pt h', 'end') + '</g>')
    F.add(f'<polyline class="axis" points="{" ".join(f"{f(tx0 + i * dx)},{f(sy(s[i]))}" for i in range(n))}" style="stroke-width:1.2"/>')
    for i in tr: F.add(f'<g class="{TR}"><circle class="pd" cx="{f(tx0 + i * dx)}" cy="{f(sy(s[i]))}" r="3.6"/></g>'); F.ob(tx0 + i * dx - 4, sy(s[i]) - 4, tx0 + i * dx + 4, sy(s[i]) + 4)
    for i in te: F.add(f'<g class="{TE}"><circle class="pf" cx="{f(tx0 + i * dx)}" cy="{f(sy(s[i]))}" r="4.6" style="stroke-width:2.2"/></g>'); F.ob(tx0 + i * dx - 5, sy(s[i]) - 5, tx0 + i * dx + 5, sy(s[i]) + 5)
    if k:
        cx = tx0 + 47.5 * dx
        F.add(f'<g class="p-slate"><line class="ps" x1="{f(cx)}" y1="{y0 + 10}" x2="{f(cx)}" y2="{y0 + 14 + ph}" style="stroke-dasharray:6 4;stroke-width:1.8"/></g>')
    F.add('</g>')
F.add(f'<g class="{TR}"><circle class="pd" cx="46" cy="258" r="4"/>' + F.T(56, 262, 'training day', 'pt sm') + '</g>')
F.add(f'<g class="{TE}"><circle class="pf" cx="150" cy="258" r="4.6" style="stroke-width:2.2"/>' + F.T(160, 262, 'test day', 'pt sm') + '</g>')
F.add(F.T(632, 262, f'days 0 to 59; average over 500 shuffles: {e_avg:.2f} °C', 'sm', 'end'))
F.done()


# ---- L. structured vs unstructured: a two-column infographic with icons ----
ICX = dict(IC, grid='<rect x="3" y="4" width="18" height="16" rx="1.5"/><path d="M3 9h18M3 14.5h18M9 4v16M15 4v16"/><path d="M3 9h18" style="stroke-width:3"/>',
           robot=IC['robot'], filter=IC['filter'], shuffle='<path d="M3 7h4l10 10h4M3 17h4l10-10h4"/><path d="M18 4l3 3-3 3M18 14l3 3-3 3"/>',
           media='<rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10.5l5-3v9l-5-3z"/>')
def icon(F, name, cx, cy, col):
    F.ob(cx - 20, cy - 20, cx + 20, cy + 20)
    return (f'<g class="{col}"><circle class="pf" cx="{f(cx)}" cy="{f(cy)}" r="20" style="stroke-width:1.4"/>'
            f'<g transform="translate({f(cx - 15)},{f(cy - 15)}) scale(1.25)" style="fill:none;stroke:var(--pc);stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round">{ICX[name]}</g></g>')
F = Fig('kinds', 640, 286, 'Two columns. Structured data: tables of rows and columns, with a fixed schema of named columns, ready for a model after encoding and scaling. Unstructured data: text, and images, audio and video, with no fixed format, which need feature extraction before a model can use them.')
cols2 = [('Structured data', 'p-teal', 8, [('docs', 'Tables', 'spreadsheets, databases, logs'),
                                          ('grid', 'Rows and columns', 'a row per example, a column per feature'),
                                          ('lock', 'A fixed schema', 'the same named columns in every row'),
                                          ('target', 'Ready for a model', 'after encoding and scaling')]),
         ('Unstructured data', 'p-purple', 330, [('text', 'Text', 'messages, reports, free-text notes'),
                                                 ('media', 'Images, audio, video', 'pixels, sound waves, frames'),
                                                 ('shuffle', 'No fixed format', 'sizes and lengths vary'),
                                                 ('filter', 'Needs feature extraction', 'a map to a vector of numbers first')])]
for k, (ttl, col, x0, rows_) in enumerate(cols2):
    F.add(f'<g class="f">' if k else '<g>')
    F.add(f'<g class="{col}"><rect class="pd" x="{x0}" y="8" width="302" height="34" rx="17"/>' + F.T(x0 + 151, 31, ttl, 'h', 'middle', 'fill:var(--surface)') + '</g>')
    F.add(f'<g class="{col}"><rect class="pf" x="{x0}" y="50" width="302" height="228" rx="12" style="stroke-width:1.2;fill-opacity:.45"/></g>')
    for i, (ic_, t1, t2) in enumerate(rows_):
        cy = 80 + i * 56
        F.add(icon(F, ic_, x0 + 32, cy, col))
        F.add(f'<g class="{col}">' + F.T(x0 + 62, cy - 3, t1, 'pt h') + '</g>' + F.T(x0 + 62, cy + 14, t2, 'sm', 'start', 'fill:var(--ink)'))
    F.add('</g>')
F.done()

# ---- M. the first 8 days as a table, split two ways (shuffled vs by time) ----
d8 = np.round(s[:8], 1); nums['first 8 days'] = d8.tolist()
te_sh = np.sort(np.random.default_rng(7).permutation(8)[:2]); assert te_sh.max() < 7; nums['shuffled test days (table)'] = te_sh.tolist()
F = Fig('timetable', 640, 286, 'The first 8 days of the temperature series as a table, split two ways. Shuffled: days ' + ' and '.join(map(str, te_sh)) + ' go to the test table and the others to the training table, so the model trains on days that come after its test days. By time: days 0 to 5 train and days 6 and 7 test, so every test day comes after all training days.')
def tbl(F, x, y, days, col_of):
    g = ''
    for j, (h, w) in enumerate([('day', 36), ('°C', 52)]):
        g += f'<rect x="{x + (0 if j == 0 else 36)}" y="{y}" width="{w}" height="20" style="fill:var(--sunk);stroke:var(--line)"/>' + F.T(x + (18 if j == 0 else 62), y + 14.5, h, 'sm', 'middle')
    for i, dd in enumerate(days):
        yy = y + 20 + i * 20; col = col_of(dd)
        g += f'<g class="{col}"><rect class="pf" x="{x}" y="{yy}" width="88" height="20" style="stroke-width:.8"/></g>'
        g += F.T(x + 18, yy + 14.5, str(dd), 'sm', 'middle', 'fill:var(--ink)') + F.T(x + 80, yy + 14.5, f'{d8[dd]:.1f}', 'sm', 'end', 'fill:var(--ink)')
    return g
for k, (ttl, te_days, note) in enumerate([('Shuffled split', te_sh, 'it trains on days that come after test days'),
                                          ('Split by time', np.array([6, 7]), 'every test day comes after all training days')]):
    x0 = 8 + k * 320; tr_days = [dd for dd in range(8) if dd not in te_days]
    cof = lambda dd, te=te_days: TE if dd in te else TR
    F.add(f'<g class="f">' if k else '<g>')
    F.add(F.T(x0, 20, ttl, 'h'))
    F.add(tbl(F, x0, 34, list(range(8)), cof))
    F.add(tbl(F, x0 + 130, 34, tr_days, lambda dd: TR) + f'<g class="{TR}">' + F.T(x0 + 226, 58, 'training', 'pt h') + '</g>')
    F.add(tbl(F, x0 + 130, 194, list(te_days), lambda dd: TE) + f'<g class="{TE}">' + F.T(x0 + 226, 218, 'test', 'pt h') + '</g>')
    F.add(f'<g class="p-slate">' + arrow(x0 + 92, 110, x0 + 126, 104, 'ps', 1.8) + arrow(x0 + 92, 140, x0 + 126, 214, 'ps', 1.8) + '</g>')
    F.add(F.T(x0, 276, note, 'sm'))
    F.add('</g>')
F.add('<line class="axis" x1="320" y1="10" x2="320" y2="278" style="stroke-dasharray:4 5"/>')
F.done()

# ---- K. the safe order of operations ----
F = Fig('safe', 640, 240, 'The safe order in six steps. 1, split first: remove duplicates and set the test set aside. 2, fit preprocessing on the training set only. 3, apply the fitted steps unchanged to every part. 4, train the model on the training set. 5, choose models and settings with the validation set. 6, test once and report.')
steps = [('Split first', 'p-slate', ['remove duplicates,', 'set the test set aside']),
         ('Fit preprocessing', TR, ['means, fill-ins, categories:', 'training rows only']),
         ('Apply to all', 'p-purple', ['the stored values, also', 'for validation and test']),
         ('Train the model', TR, ['on the training set', '']),
         ('Choose', VA, ['models and settings', 'with the validation set']),
         ('Test once', TE, ['report the final score', 'and stop'])]
bw_, bh, gap = 188, 74, 28
for k, (ttl, col, sub) in enumerate(steps):
    row, c = divmod(k, 3); x = 10 + c * (bw_ + gap); yy = 20 + row * 128
    F.add(f'<g{" class=" + chr(34) + "f" + chr(34) if k else ""}><g class="{col}"><rect class="pf" x="{x}" y="{yy}" width="{bw_}" height="{bh}" rx="10" style="stroke-width:{3 if k == 1 else 1.8}"/>'
          f'<circle class="pd" cx="{x + 18}" cy="{yy + 20}" r="11"/>' + F.T(x + 18, yy + 25, str(k + 1), '', 'middle', 'fill:var(--surface);font-weight:700')
          + F.T(x + 36, yy + 26, ttl, 'pt h') + F.T(x + 12, yy + 48, sub[0], 'sm') + (F.T(x + 12, yy + 63, sub[1], 'sm') if sub[1] else '')
          + (F.T(x + bw_ / 2, 112, 'the step to remember', 'pt sm', 'middle') if k == 1 else '') + '</g>')
    assert all(b[2] <= x + bw_ - 3 for b in F.boxes[-3:]), ('safe', 'text wider than box', ttl)
    if c < 2: F.add('<g class="p-slate">' + arrow(x + bw_ + 4, yy + bh / 2, x + bw_ + gap - 4, yy + bh / 2, 'ps', 2) + '</g>')
    elif row == 0: F.add(f'<g class="p-slate"><path class="ps" d="M{x + bw_ / 2},{yy + bh + 4} V{yy + bh + 27} H{10 + bw_ / 2} V{yy + bh + 44}" style="stroke-width:2"/>'
                         f'<path class="pd" d="M{10 + bw_ / 2},{yy + bh + 52} l-5,-10 h10 z"/></g>')
    F.add('</g>')
F.done()

json.dump(out, open(os.path.join(HERE, 'fig34.json'), 'w'), indent=1)
for k, v in nums.items(): print(k, v)
