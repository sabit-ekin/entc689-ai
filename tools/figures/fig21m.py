"""Section 2.1, matrix part: one running example A = [[2, 1], [0, 3]], x = (1, 2) across every figure."""
import json, math
import numpy as np
from svgkit import f, arrow, axes, text, tex as M
A = np.array([[2, 1], [0, 3]]); x = np.array([1, 2]); Ax = A @ x
S = np.array([[0, 1], [1, 0]]); P = np.array([[0.5, 0.5], [0.5, 0.5]]); Fl = np.array([[-1, 0], [0, 1]])
Ainv = np.linalg.inv(A)
nums = {'Ax': Ax.tolist(), 'detA': float(np.linalg.det(A)), 'Ainv*6': (Ainv * 6).round(6).tolist(), 'Ainv Ax': (Ainv @ Ax).round(9).tolist(),
        'ASx': (A @ S @ x).tolist(), 'SAx': (S @ A @ x).tolist(), 'P12': (P @ [1, 2]).tolist(), 'P21': (P @ [2, 1]).tolist()}
assert Ax.tolist() == [4, 6] and nums['ASx'] == [5, 3] and nums['SAx'] == [6, 4] and nums['P12'] == nums['P21'] == [1.5, 1.5]
out = {}
pill = lambda cx, cy, w, col, content, cls='pt h': f'<g class="{col}"><rect class="pf" x="{f(cx - w/2)}" y="{cy - 17}" width="{w}" height="34" rx="17"/>{M(cx, cy + 6, content, cls, "middle")}</g>'
def grid(x0, y0, vals, cell, cols_cls=None, rows_cls=None):
    g = []
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            col = (rows_cls[i] if rows_cls else None) or (cols_cls[j] if cols_cls else None)
            fill = f' class="{col}"' if col else ''
            rect = f'<rect class="pf" x="{x0 + j*cell}" y="{y0 + i*cell}" width="{cell}" height="{cell}"/>' if col else f'<rect x="{x0 + j*cell}" y="{y0 + i*cell}" width="{cell}" height="{cell}" style="fill:none;stroke:var(--line);stroke-width:1.4"/>'
            g.append(f'<g{fill}>{rect}{text(x0 + j*cell + cell/2, y0 + i*cell + cell/2 + 7, f(v), "h ink" if not col else "pt h", "middle", " style=\"font-size:20px\"")}</g>')
    return ''.join(g)

# ---- 1. two roles ----
g = ['<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="Left: a data matrix with three examples and two features; the first example is (1, 2). Right: the matrix A = (2, 1; 0, 3) as a function: it takes the two numbers (1, 2) and returns the two numbers (4, 6).">']
g.append(text(150, 22, 'as data: one row per example', 'h', 'middle'))
g.append(text(122, 50, 'feature 1', 'sm', 'middle')); g.append(text(190, 50, 'feature 2', 'sm', 'middle'))
rows = [[1, 2], [3, 0], [2, 5]]
for i, r in enumerate(rows):
    y = 60 + i * 40; col = 'p-blue' if i == 0 else None
    g.append(text(80, y + 26, f'example {i + 1}', 'sm', 'end'))
    for j, v in enumerate(r):
        rect = f'<rect class="pf" x="{88 + j*68}" y="{y}" width="68" height="40"/>' if col else f'<rect x="{88 + j*68}" y="{y}" width="68" height="40" style="fill:none;stroke:var(--line);stroke-width:1.4"/>'
        g.append(f'<g{" class=" + chr(34) + col + chr(34) if col else ""}>{rect}{text(122 + j*68, y + 27, str(v), "pt h" if col else "h ink", "middle", " style=" + chr(34) + "font-size:18px" + chr(34))}</g>')
g.append(M(156, 204, r'\(X\) has shape \(3 \times 2\): 3 rows, 2 columns', 'sm', 'middle'))
g.append(text(470, 22, 'as a function: numbers in, numbers out', 'h', 'middle'))
g.append(pill(352, 112, 84, 'p-blue', r'\((1, 2)\)'))
g.append(f'<g class="p-blue">{arrow(396, 112, 420, 112)}</g>')
g.append(f'<g class="p-purple"><rect class="pf" x="424" y="70" width="92" height="84" rx="8"/></g>')
g.append(grid(436, 80, A.tolist(), 32))
g.append(f'<g class="p-orange">{arrow(520, 112, 544, 112)}</g>')
g.append(pill(590, 112, 84, 'p-orange', r'\((4, 6)\)'))
g.append(f'<g class="p-purple">{M(470, 180, r"\(A\): 2 inputs, 2 outputs", "pt h", "middle")}</g>')
g.append(M(470, 204, r'an \(m \times n\) matrix takes \(n\) numbers to \(m\) numbers', 'sm', 'middle'))
g.append('</svg>'); out['roles'] = ''.join(g)

# ---- 2. rows: each output is one dot product ----
g = ['<svg class="fig big" viewBox="0 0 640 200" role="img" aria-label="A times x computed row by row: row (2, 1) dotted with (1, 2) gives 4, and row (0, 3) dotted with (1, 2) gives 6.">']
c = 52
g.append(grid(40, 46, A.tolist(), c, rows_cls=['p-teal', 'p-rose']))
g.append(M(40 + c, 30, r'\(A\)', 'h', 'middle'))
g.append(grid(176, 46, [[1], [2]], c, cols_cls=['p-blue']))
g.append(M(176 + c/2, 30, r'\(\mathbf{x}\)', 'h', 'middle'))
g.append(text(258, 46 + c + 8, '=', 'h', 'middle', ' style="font-size:24px"'))
g.append(grid(282, 46, [[4], [6]], c, rows_cls=['p-teal', 'p-rose']))
g.append(M(282 + c/2, 30, r'\(A\mathbf{x}\)', 'h', 'middle'))
g.append(text(150, 66 + c + 8, '×', 'h', 'middle', ' style="font-size:22px;display:none"'))
g.append(f'<g class="p-teal">{M(372, 46 + c/2 + 7, r"row 1: \(2\cdot 1 + 1\cdot 2 = 4\)", "pt h")}</g>')
g.append(f'<g class="p-rose">{M(372, 46 + 1.5*c + 7, r"row 2: \(0\cdot 1 + 3\cdot 2 = 6\)", "pt h")}</g>')
g.append(M(320, 190, r'each output entry is one row of \(A\) dotted with \(\mathbf{x}\): this is how a layer of neurons computes', 'sm', 'middle'))
g.append('</svg>'); out['rows'] = ''.join(g)

# ---- 3. columns: where the basis vectors land ----
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="Left: the basis vectors e1 and e2 and x = e1 + 2 e2 = (1, 2). Right: after A, e1 lands on column 1, (2, 0), and e2 on column 2, (1, 3). The unit square becomes a parallelogram, and x lands on A e1 + 2 A e2 = (4, 6).">']
o1, s1 = (60, 205), 52
P1 = lambda v: (o1[0] + v[0]*s1, o1[1] - v[1]*s1)
g.append(axes(*o1, -12, 150, -12, 150))
g.append(f'<rect x="{o1[0]}" y="{o1[1]-s1}" width="{s1}" height="{s1}" style="fill:none;stroke:var(--ink-2);stroke-width:1.3" stroke-dasharray="4 3"/>')
g.append(f'<g class="p-teal">{arrow(*o1, *P1((1, 0)), "ps", 3)}{M(P1((1, 0))[0], o1[1] + 22, r"\(\mathbf{e}_1\)", "pt h", "middle")}</g>')
g.append(f'<g class="p-rose">{arrow(*o1, *P1((0, 1)), "ps", 3)}{M(o1[0] - 8, P1((0, 1))[1] + 6, r"\(\mathbf{e}_2\)", "pt h", "end")}</g>')
g.append(f'<line class="axis" x1="{f(P1((1,0))[0])}" y1="{f(P1((1,0))[1])}" x2="{f(P1((1,2))[0])}" y2="{f(P1((1,2))[1])}" stroke-dasharray="4 4"/>')
g.append(f'<g class="p-blue">{arrow(*o1, *P1((1, 2)), "ps", 3)}{M(P1((1, 2))[0], P1((1, 2))[1] - 14, r"\(\mathbf{x} = \mathbf{e}_1 + 2\mathbf{e}_2\)", "pt h", "middle")}</g>')
g.append(f'<g class="p-purple">{arrow(232, 160, 282, 160, "ps", 2.4)}{M(257, 147, r"\(A\)", "pt h", "middle")}</g>')
o2, s2 = (330, 222), 31
P2 = lambda v: (o2[0] + v[0]*s2, o2[1] - v[1]*s2)
g.append(axes(*o2, -12, 150, -10, 200))
para = [P2(A @ np.array(v)) for v in [(0, 0), (1, 0), (1, 1), (0, 1)]]
g.append(f'<g class="p-slate"><polygon class="pf" points="{" ".join(f(a)+","+f(b) for a, b in para)}" style="fill-opacity:.7;stroke-dasharray:4 3"/></g>')
g.append(f'<g class="p-teal">{arrow(*o2, *P2((2, 0)), "ps", 3)}{M(P2((2, 0))[0], o2[1] + 22, r"\(A\mathbf{e}_1 = (2, 0)\)", "pt", "middle")}</g>')
g.append(f'<g class="p-rose">{arrow(*o2, *P2((1, 3)), "ps", 3)}{M(o2[0] - 8, P2((1, 3))[1] - 8, r"\(A\mathbf{e}_2 = (1, 3)\)", "pt", "end")}</g>')
g.append(f'<g class="p-rose"><line class="ps" x1="{f(P2((2,0))[0])}" y1="{f(P2((2,0))[1])}" x2="{f(P2((4,6))[0])}" y2="{f(P2((4,6))[1])}" stroke-dasharray="6 4" style="stroke-width:2"/></g>')
g.append(f'<g class="p-orange">{arrow(*o2, *P2((4, 6)), "ps", 3)}{M(P2((4, 6))[0] + 12, P2((4, 6))[1] + 8, r"\(A\mathbf{x} = (4, 6)\)", "pt h")}</g>')
g.append(M(480, 120, r'\(A\mathbf{x} = A\mathbf{e}_1 + 2A\mathbf{e}_2\)', 'h'))
g.append(M(480, 150, r'column 1 of \(A\) is \(A\mathbf{e}_1\)', 'sm'))
g.append(M(480, 170, r'column 2 of \(A\) is \(A\mathbf{e}_2\)', 'sm'))
g.append('</svg>'); out['colsgeo'] = ''.join(g)

# ---- 4. determinant: area factor, sign, zero ----
g = ['<svg class="fig big" viewBox="0 0 640 250" role="img" aria-label="The dashed unit square and its image under three matrices. A = (2, 1; 0, 3): a parallelogram of area 6, det A = 6. A mirror (−1, 0; 0, 1): area 1 but flipped, det = −1. P = (0.5, 0.5; 0.5, 0.5): the square flattens to a segment, det P = 0.">']
cases = [(A, 'p-blue', r'\(A = \begin{bmatrix}2&1\\0&3\end{bmatrix}\)', r'\(\det A = 2\cdot 3 - 1\cdot 0 = 6\)', 'area × 6', 70, 32),
         (Fl, 'p-orange', r'\(\begin{bmatrix}-1&0\\0&1\end{bmatrix}\)', r'\(\det = -1\)', 'area × 1, mirrored', 330, 56),
         (P, 'p-rose', r'\(P = \begin{bmatrix}0.5&0.5\\0.5&0.5\end{bmatrix}\)', r'\(\det P = 0\)', 'flattened: area 0', 520, 70)]
for Mx, col, lab, dl, words, ox, sc in cases:
    oy = 186; d = round(float(np.linalg.det(Mx)), 9)
    T = lambda p: (ox + (Mx @ np.array(p))[0]*sc, oy - (Mx @ np.array(p))[1]*sc)
    g.append(axes(ox, oy, -sc*1.4 if d < 0 else -10, sc*1.5 if d < 0 else 120, -8, 116))
    g.append(f'<rect x="{ox}" y="{oy-sc}" width="{sc}" height="{sc}" style="fill:none;stroke:var(--ink-2);stroke-width:1.4" stroke-dasharray="4 3"/>')
    pts = [T(p) for p in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    if abs(d) > 1e-9:
        g.append(f'<g class="{col}"><polygon class="pf" points="{" ".join(f(a)+","+f(b) for a, b in pts)}"/></g>')
    else:
        g.append(f'<g class="{col}"><line class="ps" x1="{ox}" y1="{oy}" x2="{f(T((1,1))[0])}" y2="{f(T((1,1))[1])}" style="stroke-width:6"/></g>')
    if d < 0:
        g.append(f'<text class="h" x="{f(ox+sc/2)}" y="{f(oy-sc/2+12)}" text-anchor="middle" style="font-size:32px" fill-opacity=".5">F</text>')
        g.append(f'<g class="{col}"><text class="pt h" transform="translate({f(ox-sc/2)},{f(oy-sc/2+12)}) scale(-1,1)" text-anchor="middle" style="font-size:32px">F</text></g>')
    cx = ox + (0 if d < 0 else 50)
    g.append(f'<g class="{col}">{M(cx, 36, lab, "pt", "middle", fs=13)}</g>')
    g.append(f'<g class="{col}">{M(cx, 216, dl, "pt h", "middle")}</g>')
    g.append(text(cx, 240, words, '', 'middle'))
g.append('</svg>'); out['det'] = ''.join(g)

# ---- 5. inverse: undo, or not ----
g = ['<svg class="fig big" viewBox="0 0 640 240" role="img" aria-label="Left: A sends (1, 2) to (4, 6), and the inverse of A sends (4, 6) back to (1, 2). Right: P sends both (1, 2) and (2, 1) to the same point (1.5, 1.5), so no matrix can tell which input it came from.">']
g.append(M(150, 24, r'\(\det A = 6\): \(A\) can be undone', 'h', 'middle'))
g.append(pill(60, 110, 76, 'p-blue', r'\((1, 2)\)'))
g.append(pill(240, 110, 76, 'p-orange', r'\((4, 6)\)'))
g.append(f'<g class="p-purple"><path class="ps" d="M100,96 C140,60 160,60 200,96" style="stroke-width:2.2"/><path class="pd" d="M202,98 L190,94 L196,86 z"/>{M(150, 62, r"\(A\)", "pt h", "middle")}</g>')
g.append(f'<g class="p-green"><path class="ps" d="M200,124 C160,160 140,160 100,124" style="stroke-width:2.2"/><path class="pd" d="M98,122 L110,126 L104,134 z"/>{M(150, 178, r"\(A^{-1}\)", "pt h", "middle")}</g>')
g.append(M(150, 212, r'\(A^{-1} = \tfrac16\begin{bmatrix}3&-1\\0&2\end{bmatrix}\)', '', 'middle', fs=13))
o, sc = (400, 196), 44
Q = lambda v: (o[0] + v[0]*sc, o[1] - v[1]*sc)
g.append(M(500, 24, r'\(\det P = 0\): \(P\) cannot be undone', 'h', 'middle'))
g.append(axes(*o, -10, 120, -10, 120))
g.append(f'<line class="axis" x1="{o[0]}" y1="{o[1]}" x2="{f(Q((2.15,2.15))[0])}" y2="{f(Q((2.15,2.15))[1])}" stroke-dasharray="5 4"/>')
for v, col in [((1, 2), 'p-blue'), ((2, 1), 'p-teal')]:
    a, b = Q(v), Q((1.5, 1.5)); dx, dy = b[0]-a[0], b[1]-a[1]; L = math.hypot(dx, dy)
    g.append(f'<g class="{col}"><circle class="pd" cx="{f(a[0])}" cy="{f(a[1])}" r="5"/>{arrow(a[0], a[1], b[0] - dx/L*8, b[1] - dy/L*8, "ps", 2)}</g>')
g.append(f'<g class="p-blue">{M(Q((1,2))[0] - 8, Q((1,2))[1] - 4, r"\((1, 2)\)", "pt", "end")}</g>')
g.append(f'<g class="p-teal">{M(Q((2,1))[0] + 8, Q((2,1))[1] + 16, r"\((2, 1)\)", "pt")}</g>')
g.append(f'<g class="p-rose"><circle class="pd" cx="{f(Q((1.5,1.5))[0])}" cy="{f(Q((1.5,1.5))[1])}" r="6"/>{M(Q((1.5,1.5))[0] + 14, Q((1.5,1.5))[1] + 8, r"\((1.5, 1.5)\)", "pt h")}</g>')
g.append(M(552, 72, 'two inputs, one output:', 'sm', 'middle')); g.append(M(552, 90, 'which one was it?', 'sm', 'middle'))
g.append('</svg>'); out['inverse'] = ''.join(g)

# ---- 6. order matters: AS vs SA ----
g = ['<svg class="fig big" viewBox="0 0 640 200" role="img" aria-label="Two orders. S swaps the coordinates. Apply S first, then A: (1, 2) goes to (2, 1), then to (5, 3). Apply A first, then S: (1, 2) goes to (4, 6), then to (6, 4). The results differ, so AS is not SA.">']
for k, (first, mid, second, res, lab, cm, cr) in enumerate([('S', '(2, 1)', 'A', '(5, 3)', r'\(AS\mathbf{x}\): \(S\) first, then \(A\)', 'p-teal', 'p-orange'),
                                                             ('A', '(4, 6)', 'S', '(6, 4)', r'\(SA\mathbf{x}\): \(A\) first, then \(S\)', 'p-orange', 'p-purple')]):
    y = 62 + k * 82
    g.append(M(20, y - 32, lab, 'h'))
    g.append(pill(60, y, 76, 'p-blue', r'\((1, 2)\)'))
    g.append(f'<g class="p-slate">{arrow(100, y, 168, y)}</g>{M(134, y - 10, rf"\({first}\)", "h ink", "middle")}')
    g.append(pill(214, y, 76, cm, rf'\({mid}\)'))
    g.append(f'<g class="p-slate">{arrow(254, y, 322, y)}</g>{M(288, y - 10, rf"\({second}\)", "h ink", "middle")}')
    g.append(pill(368, y, 76, cr, rf'\({res}\)'))
g.append(M(440, 62, r'\(S = \begin{bmatrix}0&1\\1&0\end{bmatrix}\)', '')); g.append(M(440, 104, 'swaps the two coordinates', 'sm'))
g.append(M(430, 140, r'\((5, 3) \ne (6, 4)\), so \(AS \ne SA\)', 'h'))
g.append(M(430, 162, r'\(AS\) means: apply \(S\) first', 'sm'))
g.append('</svg>'); out['order'] = ''.join(g)
print(json.dumps(nums)); json.dump(out, open('fig21m.json', 'w'))
