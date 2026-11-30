import math, json
from svgkit import f, arrow, axes, text
out = {}

# ---- A. dot product = weighted sum (neuron) ----
w = [0.5, -1, 2]; x = [2, 1, 0.5]; b = 0.5
prods = [wi * xi for wi, xi in zip(w, x)]; s = sum(prods); z = s + b
assert prods == [1, -1, 1] and s == 1 and z == 1.5
g = ['<svg class="fig" viewBox="0 0 640 200" role="img" aria-label="A neuron as a dot product: inputs 2, 1 and 0.5 times weights 0.5, minus 1 and 2 give 1, minus 1 and 1. Their sum is 1; adding the bias 0.5 gives z = 1.5.">']
ys = [45, 100, 155]; sx = 250
for i in range(3):
    col = 'p-teal' if w[i] > 0 else 'p-rose'
    g.append(f'<g class="p-blue"><circle class="pf" cx="60" cy="{ys[i]}" r="22"/>{text(60, ys[i]+5, f(x[i]), "pt h", "middle")}</g>')
    g.append(f'<g class="{col}">{arrow(84, ys[i], sx-30, 100 + (ys[i]-100)*0.25, "ps", 1.5 + 1.2*abs(w[i]))}'
             f'{text(150, (ys[i]+100)/2 - 8 + (0 if i==1 else (ys[i]-100)*0.18), "w = " + f(w[i]).replace("-", "−"), "pt", "middle")}</g>')
    g.append(text(18, ys[i] + 5, f'x{"₁₂₃"[i]}', 'lbl'))
SIG = text(sx, 108, "Σ", "pt h", "middle", ' style="font-size:24px"')
g.append(f'<g class="p-purple"><circle class="pf" cx="{sx}" cy="100" r="28"/>{SIG}</g>')
g.append(text(sx, 150, '+ b = 0.5', '', 'middle'))
g.append(f'<g class="p-purple">{arrow(sx+30, 100, 330, 100, "ps")}</g>')
g.append(text(338, 106, 'z = 1.5', 'lbl'))
# right: product bars
bx0, by0, unit = 500, 0, 46
g.append(text(500, 24, 'products wᵢxᵢ', 'h', 'middle'))
g.append(f'<line class="axis" x1="{bx0}" y1="36" x2="{bx0}" y2="176"/>')
for i, p in enumerate(prods):
    y = 44 + i * 34; col = 'p-teal' if p > 0 else 'p-rose'
    x0, wd = (bx0, p * unit) if p > 0 else (bx0 + p * unit, -p * unit)
    g.append(f'<g class="{col}"><rect class="pf" x="{f(x0)}" y="{y}" width="{f(wd)}" height="24" rx="3"/>'
             f'{text(bx0 + (p*unit + (8 if p > 0 else -8)), y + 17, ("+" if p > 0 else "−") + f(abs(p)), "pt", "start" if p > 0 else "end")}</g>')
g.append(f'<g class="p-purple"><rect class="pf" x="{bx0}" y="{44+3*34}" width="{f(s*unit)}" height="24" rx="3"/>{text(bx0 + s*unit + 8, 44+3*34+17, "sum = 1", "pt")}</g>')
g.append('</svg>')
out['dot'] = ''.join(g)

# ---- B. angle and projection: three panels ----
a = (3, 1); bs = [(1, 2), (-1, 3), (-2, 1)]
g = ['<svg class="fig" viewBox="0 0 640 228" role="img" aria-label="Three panels with a = (3, 1). With b = (1, 2) the angle is 45 degrees, a·b = 5 and the projection of a onto b is (1, 2). With b = (−1, 3) the angle is 90 degrees, a·b = 0 and the projection is zero. With b = (−2, 1) the angle is 135 degrees, a·b = −5 and the projection (2, −1) points away from b.">']
sc = 26
for k, bv in enumerate(bs):
    ox, oy = 110 + k * 213, 120
    dot = a[0]*bv[0] + a[1]*bv[1]
    th = math.degrees(math.acos(dot / (math.hypot(*a) * math.hypot(*bv))))
    t = dot / (bv[0]**2 + bv[1]**2); pr = (t * bv[0], t * bv[1])
    P = lambda v: (ox + v[0]*sc, oy - v[1]*sc)
    g.append(f'<clipPath id="c2a-clip{k}"><rect x="{ox-88}" y="{oy-100}" width="{190}" height="{148}"/></clipPath>')
    g.append(axes(ox, oy, -78, 92, -44, 92))
    # line through b
    L = 3.4
    p1, p2 = P((-bv[0]/math.hypot(*bv)*L, -bv[1]/math.hypot(*bv)*L)), P((bv[0]*0.92, bv[1]*0.92))   # the line stops short of b's label
    g.append(f'<line class="axis" x1="{f(p1[0])}" y1="{f(p1[1])}" x2="{f(p2[0])}" y2="{f(p2[1])}" stroke-dasharray="4 4" clip-path="url(#c2a-clip{k})"/>')
    if abs(dot) > 1e-9:
        A, Pp = P(a), P(pr)
        g.append(f'<line class="axis" x1="{f(A[0])}" y1="{f(A[1])}" x2="{f(Pp[0])}" y2="{f(Pp[1])}" stroke-dasharray="2 3"/>')
        g.append(f'<g class="p-green"><line class="ps" x1="{ox}" y1="{oy}" x2="{f(Pp[0])}" y2="{f(Pp[1])}" style="stroke-width:6;stroke-opacity:.55"/></g>')
    g.append(f'<g class="p-blue">{arrow(ox, oy, *P(a))}{text(P(a)[0]+4, P(a)[1]+4, "a", "pt h")}</g>')
    g.append(f'<g class="p-orange">{arrow(ox, oy, *P(bv))}{text(P(bv)[0]+(6 if bv[0]>0 else -14), P(bv)[1]-4, "b", "pt h")}</g>')
    sign = '&gt; 0' if dot > 0 else ('&lt; 0' if dot < 0 else '')
    g.append(text(ox + 2, 196, f'a·b = {f(dot).replace("-", "−")} {sign}'.strip(), 'h', 'middle'))
    g.append(text(ox + 2, 218, f'θ = {round(th)}°', '', 'middle'))
    out.setdefault('angle_nums', []).append((dot, round(th, 4), pr))
g.append('<g class="p-green">' + text(110 + 2*213 + 66, 168, 'projection', 'pt sm', 'middle') + '</g></svg>')
out['angle'] = ''.join(g)

# ---- C. matrix: a table of data, or a function ----
g = ['<svg class="fig" viewBox="0 0 640 200" role="img" aria-label="Left: a data matrix X with one row per example and one column per feature; one row is highlighted. Right: the matrix A as a function, sending the vector x = (1, 2) to Ax = (4, 6).">']
cw, ch, X0, Y0 = 44, 24, 70, 40
g.append(text(X0 + 2*cw, 26, 'features →', 'sm', 'middle'))
g.append(f'<g class="p-blue"><rect class="pf" x="{X0}" y="{Y0+ch}" width="{4*cw}" height="{ch}"/></g>')
for r in range(6):
    for c in range(4):
        g.append(f'<rect x="{X0+c*cw}" y="{Y0+r*ch}" width="{cw}" height="{ch}" style="fill:none;stroke:var(--line);stroke-width:1.2"/>')
g.append(f'<g class="p-blue">{text(X0+4*cw+10, Y0+ch+17, "one example", "pt sm")}</g>')
g.append(text(X0 - 8, Y0 + 3*ch + 4, 'examples', 'sm', 'end'))
g.append(text(X0 + 2*cw, Y0 + 6*ch + 26, 'X: n × d (a data set)', 'h', 'middle'))
# function view
sc = 20; ox1, oy1 = 360, 168; ox2, oy2 = 520, 168
g.append(axes(ox1, oy1, -10, 80, -8, 135)); g.append(axes(ox2, oy2, -10, 100, -8, 135))
g.append(f'<g class="p-blue">{arrow(ox1, oy1, ox1+1*sc, oy1-2*sc)}{text(ox1+1*sc+6, oy1-2*sc, "x = (1, 2)", "pt")}</g>')
g.append(f'<g class="p-purple">{arrow(424, 92, 496, 92, "ps")}{text(460, 82, "A", "pt h", "middle")}</g>')
g.append(f'<g class="p-orange">{arrow(ox2, oy2, ox2+4*sc, oy2-6*sc)}{text(ox2+4*sc-4, oy2-6*sc-8, "Ax = (4, 6)", "pt", "end")}</g>')
g.append(text(490, 196, 'A: a function from vectors to vectors', 'h', 'middle'))
g.append('</svg>')
out['mat'] = ''.join(g)

# ---- D. two ways to compute Ax ----
A = [[2, 1], [0, 3]]; xv = [1, 2]
Ax = [A[0][0]*xv[0] + A[0][1]*xv[1], A[1][0]*xv[0] + A[1][1]*xv[1]]; assert Ax == [4, 6]
g = ['<svg class="fig" viewBox="0 0 640 210" role="img" aria-label="Left, row view: row (2, 1) dotted with (1, 2) gives 4 and row (0, 3) dotted with (1, 2) gives 6. Right, column view: 1 times column (2, 0) plus 2 times column (1, 3), placed tip to tail, ends at (4, 6).">']
g.append(text(150, 26, 'Row view: one dot product per row', 'h', 'middle'))
for r, (row, col) in enumerate(zip(A, ['p-teal', 'p-rose'])):
    y = 66 + r * 62
    g.append(f'<g class="{col}"><rect class="pf" x="30" y="{y-22}" width="96" height="34" rx="5"/>{text(78, y, f"[ {row[0]}  {row[1]} ]", "pt h", "middle")}</g>')
    g.append(text(140, y, '·', 'lbl', 'middle'))
    g.append(f'<g class="p-blue">{text(178, y, "(1, 2)", "pt h", "middle")}</g>')
    g.append(text(214, y, '=', 'lbl', 'middle'))
    g.append(f'<g class="{col}">{text(252, y, f"{row[0]}·1 + {row[1]}·2 = {Ax[r]}", "pt", "middle")}</g>')
g.append(text(150, 196, 'neurons: row i = the weights of neuron i', 'sm', 'middle'))
# column view
sc = 24; ox, oy = 410, 182
g.append(text(500, 26, 'Column view: combine the columns', 'h', 'middle'))
g.append(axes(ox, oy, -10, 130, -8, 150))
c1 = (2*sc, 0); c2end = (4*sc, 6*sc)
g.append(f'<g class="p-teal">{arrow(ox, oy, ox+2*sc, oy)}{text(ox+sc, oy+16, "1·(2, 0)", "pt sm", "middle")}</g>')
g.append(f'<g class="p-rose">{arrow(ox+2*sc, oy, ox+4*sc, oy-6*sc)}{text(ox+3*sc+8, oy-3*sc, "2·(1, 3)", "pt sm")}</g>')
g.append(f'<g class="p-orange">{arrow(ox, oy, ox+4*sc, oy-6*sc, "ps", 2)}</g>')
g.append(f'<g class="p-orange">{text(ox+4*sc-6, oy-6*sc-4, "Ax = (4, 6)", "pt", "end")}</g>')
g.append('</svg>')
out['cols'] = ''.join(g)

# ---- E. determinant: three cases ----
cases = [([[2, 1], [0, 3]], 'p-blue', 'det = 6', 'area × 6'),
         ([[-1, 0], [0, 1]], 'p-orange', 'det = −1', 'mirrored'),
         ([[1, 2], [2, 4]], 'p-rose', 'det = 0', 'flattened: no inverse')]
g = ['<svg class="fig" viewBox="0 0 640 215" role="img" aria-label="The unit square, dashed, and its image under three matrices. (2, 1; 0, 3) has determinant 6 and makes the square a parallelogram six times larger. (−1, 0; 0, 1) has determinant −1 and mirrors it; the letter F reads backwards. (1, 2; 2, 4) has determinant 0 and flattens the square onto a line segment.">']
sc = 24
for k, (M, col, l1, l2) in enumerate(cases):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    ox, oy = (78, 170) if k != 1 else (320, 170)
    if k == 2: ox = 500
    if k == 0: ox = 70
    T = lambda p: (ox + (M[0][0]*p[0] + M[0][1]*p[1])*sc, oy - (M[1][0]*p[0] + M[1][1]*p[1])*sc)
    g.append(axes(ox, oy, -60 if k == 1 else -12, 100, -10, 150))
    g.append(f'<rect x="{ox}" y="{oy-sc}" width="{sc}" height="{sc}" style="fill:none;stroke:var(--ink-2);stroke-width:1.4" stroke-dasharray="4 3"/>')
    pts = [T(p) for p in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    if det != 0:
        g.append(f'<g class="{col}"><polygon class="pf" points="{" ".join(f(px)+","+f(py) for px, py in pts)}" style="fill-opacity:.9"/></g>')
    else:
        far = max(pts, key=lambda p: math.hypot(p[0]-ox, p[1]-oy))
        g.append(f'<g class="{col}"><line class="ps" x1="{ox}" y1="{oy}" x2="{f(far[0])}" y2="{f(far[1])}" style="stroke-width:6"/></g>')
    if k == 1:
        g.append(f'<g class="{col}"><text class="pt h" transform="translate({f(ox-sc/2)},{f(oy-5)}) scale(-1,1)" text-anchor="middle">F</text></g>')
        g.append(f'<text class="h" x="{f(ox+sc/2)}" y="{f(oy-5)}" text-anchor="middle" style="fill:var(--ink-2)">F</text>')
    g.append(f'<g class="{col}">{text(ox + (30 if k != 1 else 0), 198, l1, "pt h", "middle")}</g>')
    g.append(text(ox + (30 if k != 1 else 0), 213, l2, 'sm', 'middle'))
    out.setdefault('dets', []).append(det)
g.append('</svg>')
out['inv'] = ''.join(g)
print(json.dumps({k: v for k, v in out.items() if not isinstance(v, str)}))
json.dump({k: v for k, v in out.items() if isinstance(v, str)}, open('fig21.json', 'w'))
