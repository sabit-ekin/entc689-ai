import sys, json, math
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'site', 'py'))
import numpy as np
from course import x, y
from svgkit import f, arrow, axes, text
out = {}
# ---- eigenvector idea: two panels ----
A = np.array([[2, 1], [1, 2]])
v, e1 = np.array([1, 1]), np.array([1, 0]); Av, Ae1 = A @ v, A @ e1
ang = math.degrees(math.atan2(Ae1[1], Ae1[0])); assert list(Av) == [3, 3] and list(Ae1) == [2, 1]
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Left: with A = (2, 1; 1, 2), the vector (1, 1) is sent to (3, 3), on the same line: an eigenvector with eigenvalue 3. Right: (1, 0) is sent to (2, 1), turned by about 26.6 degrees: not an eigenvector.">']
sc = 46
for k, (inp, outv, col, title, sub) in enumerate([(v, Av, 'p-green', 'eigenvector: only stretched', 'A(1, 1) = (3, 3) = 3·(1, 1)'),
                                                   (e1, Ae1, 'p-rose', 'not an eigenvector: turned', f'A(1, 0) = (2, 1), turned {ang:.1f}°')]):
    ox, oy = 70 + k * 330, 205
    g.append(axes(ox, oy, -14, 175, -10, 170))
    if k == 0:
        g.append(f'<line class="axis" x1="{ox-10}" y1="{oy+10}" x2="{ox+165}" y2="{oy-165}" stroke-dasharray="5 5"/>')
    g.append(f'<g class="p-blue">{arrow(ox, oy, ox+inp[0]*sc, oy-inp[1]*sc, "ps", 3)}{text(ox+inp[0]*sc+(8 if k else -10), oy-inp[1]*sc+(18 if k else -4), "x", "pt h", "start" if k else "end")}</g>')
    g.append(f'<g class="{col}">{arrow(ox, oy, ox+outv[0]*sc, oy-outv[1]*sc, "ps", 3)}{text(ox+outv[0]*sc+12, oy-outv[1]*sc+(22 if k == 0 else 0), "Ax", "pt h")}</g>')
    g.append(f'<g class="{col}">{text(ox+95, 22, title, "pt h", "middle")}</g>')
    g.append(text(ox+95, 243, sub, '', 'middle'))
g.append('</svg>'); out['idea'] = ''.join(g)

# ---- symmetric: the 40 points and the covariance eigenvectors ----
X = np.c_[x, y]; C = np.cov(X.T); w, V = np.linalg.eigh(C); m = X.mean(0)
frac = w[1] / w.sum()
assert abs(w[1] - 4.402) < 1e-3 and abs(frac - 0.98) < 0.005
sx, sy, X0, Y0 = 40, 28, 150, 228   # data units -> px (x 0..4, y 0..7.5)
P = lambda p: (X0 + p[0]*sx, Y0 - p[1]*sy)
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="The 40 course points with the two eigenvectors of their covariance matrix drawn from the mean. The long one, eigenvalue 4.40, points about 61 degrees up and carries 98 percent of the spread. The short one, eigenvalue 0.09, is perpendicular to it.">']
g.append(axes(X0, Y0, -6, 4.3*sx, -6, 7.8*sy))
g.append(text(X0 + 4.3*sx, Y0 + 16, 'x', 'lbl', 'end')); g.append(text(X0 - 10, Y0 - 7.6*sy, 'y', 'lbl', 'end'))
g.append('<g class="p-slate">' + ''.join(f'<circle class="pd" cx="{f(P(p)[0])}" cy="{f(P(p)[1])}" r="3.6" style="opacity:.75"/>' for p in X) + '</g>')
for i, col in [(1, 'p-orange'), (0, 'p-teal')]:
    L = 2 * math.sqrt(w[i]); d = V[:, i] * (1 if V[1, i] > 0 else -1)
    a, b = P(m - d*L), P(m + d*L)
    g.append(f'<g class="{col}">{arrow(*P(m), *b, "ps", 3.4)}<line class="ps" x1="{f(P(m)[0])}" y1="{f(P(m)[1])}" x2="{f(a[0])}" y2="{f(a[1])}" style="stroke-width:3.4;opacity:.45"/></g>')
g.append(f'<g class="p-orange"><text class="pt h" x="400" y="80">λ₁ = {w[1]:.2f}</text><text class="pt" x="400" y="100">the long direction: {frac*100:.0f}% of the spread</text></g>')
g.append(f'<g class="p-teal"><text class="pt h" x="400" y="150">λ₂ = {w[0]:.2f}</text><text class="pt" x="400" y="170">perpendicular to the first</text></g>')
g.append(text(400, 215, 'covariance matrix of the 40 points: symmetric', 'sm'))
g.append('</svg>'); out['sym'] = ''.join(g)
print(json.dumps({'ang': round(ang, 2), 'w': w.round(3).tolist(), 'frac': round(frac, 4), 'mean': m.round(3).tolist()}))
json.dump(out, open('fig22.json', 'w'))
