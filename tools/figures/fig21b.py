import math, json
from svgkit import f, arrow, axes, text
out = {}
# ---- D. two ways to compute Ax (bigger, no overlaps) ----
A = [[2, 1], [0, 3]]; xv = [1, 2]
Ax = [A[0][0]*xv[0] + A[0][1]*xv[1], A[1][0]*xv[0] + A[1][1]*xv[1]]; assert Ax == [4, 6]
g = ['<svg class="fig" viewBox="0 0 640 242" role="img" aria-label="Left, row view: row (2, 1) dotted with (1, 2) gives 4 and row (0, 3) dotted with (1, 2) gives 6. Right, column view: 1 times column (2, 0) plus 2 times column (1, 3), placed tip to tail, ends at (4, 6).">']
g.append(text(170, 24, 'Row view: one dot product per row', 'h', 'middle'))
for r, (row, col) in enumerate(zip(A, ['p-teal', 'p-rose'])):
    y = 82 + r * 70
    g.append(f'<g class="{col}"><rect class="pf" x="20" y="{y-24}" width="92" height="36" rx="5"/>{text(66, y, f"[ {row[0]}  {row[1]} ]", "pt h", "middle")}</g>')
    g.append(text(126, y, '·', 'h', 'middle'))
    g.append(f'<g class="p-blue">{text(164, y, "(1, 2)", "pt h", "middle")}</g>')
    g.append(text(204, y, '=', 'h', 'middle'))
    g.append(f'<g class="{col}">{text(220, y, f"{row[0]}·1 + {row[1]}·2 = {Ax[r]}", "pt h")}</g>')
g.append(text(170, 216, 'row i holds the weights of neuron i', 'sm', 'middle'))
sc = 30; ox, oy = 430, 215
g.append(text(515, 24, 'Column view: mix the columns', 'h', 'middle'))
g.append(axes(ox, oy, -10, 150, -6, 184))
g.append(f'<g class="p-teal">{arrow(ox, oy, ox+2*sc, oy)}{text(ox+sc, oy+22, "1·(2, 0)", "pt sm", "middle")}</g>')
g.append(f'<g class="p-rose">{arrow(ox+2*sc, oy, ox+4*sc, oy-6*sc)}{text(ox+3*sc+10, oy-3*sc+10, "2·(1, 3)", "pt sm")}</g>')
g.append(f'<g class="p-orange">{arrow(ox, oy, ox+4*sc, oy-6*sc, "ps", 2)}{text(ox+4*sc-14, oy-6*sc+8, "Ax = (4, 6)", "pt h", "end")}</g>')
g.append('</svg>')
out['cols'] = ''.join(g)

# ---- E. determinant: three cases, larger panels ----
g = ['<svg class="fig" viewBox="0 0 640 225" role="img" aria-label="The unit square, dashed, and its image under three matrices. (2, 1; 0, 3) has determinant 6 and makes the square a parallelogram six times larger. (−1, 0; 0, 1) has determinant −1 and mirrors it; the letter F reads backwards. (1, 2; 2, 4) has determinant 0 and flattens the square onto a line segment.">']
cases = [([[2, 1], [0, 3]], 'p-blue', 'det = 6', 'area × 6', 60, 36),
         ([[-1, 0], [0, 1]], 'p-orange', 'det = −1', 'mirrored', 330, 60),
         ([[1, 2], [2, 4]], 'p-rose', 'det = 0', 'flattened: no inverse', 500, 24)]
dets = []
for M, col, l1, l2, ox, sc in cases:
    oy = 180
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]; dets.append(det)
    T = lambda p: (ox + (M[0][0]*p[0] + M[0][1]*p[1])*sc, oy - (M[1][0]*p[0] + M[1][1]*p[1])*sc)
    g.append(axes(ox, oy, -sc*1.5 if det == -1 else -10, sc*1.6 if det == -1 else 130, -8, 160))
    g.append(f'<rect x="{ox}" y="{oy-sc}" width="{sc}" height="{sc}" style="fill:none;stroke:var(--ink-2);stroke-width:1.4" stroke-dasharray="4 3"/>')
    pts = [T(p) for p in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    if det != 0:
        g.append(f'<g class="{col}"><polygon class="pf" points="{" ".join(f(px)+","+f(py) for px, py in pts)}"/></g>')
    else:
        far = max(pts, key=lambda p: math.hypot(p[0]-ox, p[1]-oy))
        g.append(f'<g class="{col}"><line class="ps" x1="{ox}" y1="{oy}" x2="{f(far[0])}" y2="{f(far[1])}" style="stroke-width:6"/></g>')
    if det == -1:
        fs = 'style="font-size:36px"'
        g.append(f'<text class="h" x="{f(ox+sc/2)}" y="{f(oy-sc/2+13)}" text-anchor="middle" {fs} fill-opacity=".55">F</text>')
        g.append(f'<g class="{col}"><text class="pt h" transform="translate({f(ox-sc/2)},{f(oy-sc/2+13)}) scale(-1,1)" text-anchor="middle" {fs}>F</text></g>')
    cx = ox + (0 if det == -1 else 55)
    g.append(f'<g class="{col}">{text(cx, 204, l1, "pt h", "middle")}</g>')
    g.append(text(cx, 220, l2, '', 'middle'))
assert dets == [6, -1, 0]
g.append('</svg>')
out['inv'] = ''.join(g)
json.dump(out, open('fig21b.json', 'w')); print('ok', dets)
